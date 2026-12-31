############################################################
# ECG WEBDATASET BUILDER (SPLIT-AWARE & DECENTRALIZED)
############################################################

from pathlib import Path
import os
import wfdb
import random
import numpy as np
import pandas as pd
import webdataset as wds
from multiprocessing import Pool, cpu_count
from scipy.signal import butter, filtfilt, resample_poly, find_peaks

# Lock the random seed so your splits are identical if you re-run this
random.seed(42)

############################################################
# CONFIGURATION
############################################################
TARGET_FS = 250
WINDOW_SECONDS = 15
WINDOW_SIZE = TARGET_FS * WINDOW_SECONDS

# Train overlaps by 50% to double data. Val/Test do NOT overlap.
STRIDE_TRAIN = WINDOW_SIZE // 2
STRIDE_EVAL = WINDOW_SIZE

SHARD_SIZE = 2048

BASE_DIR = str(Path(__file__).resolve().parents[1])  
OUTPUT_DIR = os.path.join(BASE_DIR, r"dataset/ecg_ssl_dataset_2")

os.makedirs(OUTPUT_DIR, exist_ok=True)

############################################################
# SIGNAL PROCESSING & EXTRACTION
############################################################
MAX_RR = 100

def bandpass_filter(signal, fs, low=0.5, high=100):
    nyq = 0.5 * fs
    b, a = butter(4, [low/nyq, high/nyq], btype="band")
    return filtfilt(b, a, signal)

def resample_signal(signal, fs):
    if fs == TARGET_FS: return signal
    return resample_poly(signal, TARGET_FS, fs)

def detect_r_peaks_pan_tompkins(signal, fs=250):
    nyq = 0.5 * fs
    b, a = butter(1, [5/nyq, 15/nyq], btype='band')
    filtered = filtfilt(b, a, signal)

    diff = np.diff(filtered)
    squared = diff ** 2

    window_size = int(0.15 * fs)
    mwa = np.convolve(squared, np.ones(window_size)/window_size, mode='same')

    peaks, _ = find_peaks(mwa, distance=int(0.2 * fs))
    return peaks

def load_qrs_annotations(record_path):
    qrs_path = record_path + ".qrs"

    if not os.path.exists(qrs_path):
        return None

    try:
        data = np.loadtxt(qrs_path)
        if data.ndim == 0:
            data = np.array([data])
        return data.astype(np.int32)
    except:
        return None

def extract_rr(signal):
    try:
        peaks = detect_r_peaks_pan_tompkins(signal, TARGET_FS)
        
        if len(peaks) < 3:
            return None, None
        
        rr = np.diff(peaks) / TARGET_FS
        rr = rr[(rr > 0.3) & (rr < 2.0)]
        
        if len(rr) < 3:
            return None, None
        
        return peaks.astype(np.int32), rr.astype(np.float32)
    except Exception:
        return None, None
def generate_qrs_mask(signal_length, rpeaks):
    """
    Peak-centered mask (sharp supervision)
    """
    mask = np.zeros(signal_length, dtype=np.int8)

    if rpeaks is None or len(rpeaks) == 0:
        return mask

    half_width = 5   # 🔥 CRITICAL FIX (was ~25)

    for peak in rpeaks:
        left = max(0, peak - half_width)
        right = min(signal_length, peak + half_width)
        mask[left:right] = 1

    return mask 

def extract_lead(record):
    leads = record.sig_name
    preferred = ["MLII", "II", "LeadII", "ECG1", "CH0"]
    for p in preferred:
        if p in leads:
            idx = leads.index(p)
            return record.p_signal[:, idx]
    return record.p_signal[:, 0]

def map_holter_label(note):
    note = str(note).upper().replace('\x00', '').strip()
    if any(x in note for x in ["AFIB", "AF"]): return 1
    if any(x in note for x in ["N", "NORM"]):  return 0
    if note == "" or note == "NONE":           return 0 
    return 2 

def ptb_label_map(scp_codes):
    scp_codes = str(scp_codes).upper()
    if "AFIB" in scp_codes or "AFLT" in scp_codes: return 1
    if "NORM" in scp_codes:                        return 0
    return 2

############################################################
# DECENTRALIZED WORKER PROCESS
############################################################
def process_task_chunk(args):
    worker_id, tasks = args
    writers = {}
    counters = {}

    def get_writer(ds_name, split):
        # We now track writers by both Dataset AND Split
        key = (ds_name, split)
        if key not in writers:
            ds_dir = os.path.join(OUTPUT_DIR, ds_name)
            os.makedirs(ds_dir, exist_ok=True)
            
            raw_pattern = os.path.join(ds_dir, f"{split}-w{worker_id:02d}-%06d.tar")
            shard_pattern = f"file:{raw_pattern.replace(os.sep, '/')}"
            
            writers[key] = wds.ShardWriter(shard_pattern, maxcount=SHARD_SIZE)
            counters[key] = 0
        return writers[key]

    for task in tasks:
        # Now unpacking the 'split' variable as well
        task_type, record_path, dataset_name, extra_meta, split = task
        record_name = os.path.basename(record_path)
        
        try:
            record = wfdb.rdrecord(record_path)
            qrs_full = load_qrs_annotations(record_path)
            original_fs = record.fs
            signal = extract_lead(record)
            signal = resample_signal(signal, original_fs)
            signal = bandpass_filter(signal, TARGET_FS)
            
            signal = np.nan_to_num(signal)
            signal = signal.astype(np.float32)
            
            label_state = np.zeros(len(signal), dtype=int)

            if task_type == 'wfdb':
                try:
                    ann = wfdb.rdann(record_path, "atr")
                    current_label = 0 
                    for s, symbol, aux in zip(ann.sample, ann.symbol, ann.aux_note):
                        if symbol == '+' or (isinstance(aux, str) and aux.strip()):
                            if isinstance(aux, str):
                                clean_aux = aux.replace('\x00', '').strip()
                                if clean_aux: current_label = map_holter_label(clean_aux)
                            resampled_s = int(s * (TARGET_FS / original_fs))
                            if resampled_s < len(label_state): label_state[resampled_s:] = current_label
                except Exception as e:
                    error_log_path = os.path.join(OUTPUT_DIR, "annotation_errors.log")
                    with open(error_log_path, "a") as f:
                        f.write(f"{record_path} | {str(e)}\n") 
            elif task_type == 'ptbxl':
                label_state[:] = ptb_label_map(extra_meta)

            writer = get_writer(dataset_name, split)
            
            # DYNAMIC STRIDE: Overlap only on training data
            stride = STRIDE_TRAIN if split == 'train' else STRIDE_EVAL

            # Pad short signals to at least one window
            if len(signal) < WINDOW_SIZE:
                repeat_times = int(np.ceil(WINDOW_SIZE / len(signal)))
                signal = np.tile(signal, repeat_times)[:WINDOW_SIZE]
                label_state = np.tile(label_state, repeat_times)[:WINDOW_SIZE]

            for i in range(0, len(signal) - WINDOW_SIZE + 1, stride):
                seg = signal[i : i + WINDOW_SIZE]
                window_labels = label_state[i : i + WINDOW_SIZE]

                # ---------------- LABEL ----------------
                if 1 in window_labels:   final_label = 1
                elif 2 in window_labels: final_label = 2
                else:                    final_label = 0

                # ---------------- BASIC FILTER ----------------
                seg = np.clip(seg, -5, 5)

                if np.std(seg) < 0.05:
                    continue

                seg = (seg - np.mean(seg)) / (np.std(seg) + 1e-6)

                # ================= PEAK SOURCE =================
                if qrs_full is not None:
                    # use true peaks
                    rpeaks = qrs_full - i
                    rpeaks = rpeaks[(rpeaks >= 0) & (rpeaks < WINDOW_SIZE)]
                    source = "qrs"
                else:
                    # fallback
                    rpeaks = detect_r_peaks_pan_tompkins(seg, TARGET_FS)
                    source = "detected"

                if rpeaks is None or len(rpeaks) < 2:
                    continue

                # ---------------- QRS MASK ----------------
                qrs_mask = generate_qrs_mask(len(seg), rpeaks)

                # ---------------- WRITE SAMPLE ----------------
                key = f"{dataset_name}_{split}_{record_name}_{i:06d}"

                sample = {
                    "__key__": key,
                    "ecg.npy": seg.astype(np.float32),
                    # "label.cls": str(final_label),
                    # "rpeaks.npy": rpeaks,
                    "qrs_mask.npy": qrs_mask.astype(np.int8),
                    "metadata.txt": source
                }

                writer.write(sample)
                counters[(dataset_name, split)] += 1

        except Exception as e:
            # THE FIX: Log the error safely to a worker-specific file instead of silent pass
            error_log_path = os.path.join(OUTPUT_DIR, f"worker_{worker_id:02d}_errors.log")
            with open(error_log_path, "a") as err_file:
                err_file.write(f"FAILED: {record_path} | ERROR: {str(e)}\n")
            continue # Safely move to the next record 

    for key, w in writers.items():
        w.close()

    return worker_id, counters

############################################################
# HELPER: CHUNKING & SPLITTING
############################################################
def chunk_list(lst, n):
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(n)]

def get_splits(items, train_frac=0.90, val_frac=0.05):
    """Assigns elements to train/val/test pools randomly."""
    items_copy = list(items)
    random.shuffle(items_copy)
    n = len(items_copy)
    train_end = int(n * train_frac)
    val_end = train_end + int(n * val_frac)
    
    splits = {}
    for item in items_copy[:train_end]:   splits[item] = "train"
    for item in items_copy[train_end:val_end]: splits[item] = "val"
    for item in items_copy[val_end:]:     splits[item] = "test"
    return splits

############################################################
# ENTRYPOINT & TASK GATHERING
############################################################
if __name__ == "__main__":
    wfdb_datasets = {
        "mitbih_arrhythmia": os.path.join(BASE_DIR, r"dataset/mitbih_arrhythmia"),
        "mitbih_af": os.path.join(BASE_DIR, r"dataset/mitbih_af"),
        "longterm_af": os.path.join(BASE_DIR, r"dataset/longterm_af"),
        "paroxysmal_af": os.path.join(BASE_DIR, r"dataset/paroxysmal_af"),
        "shdb_af": os.path.join(BASE_DIR, r"dataset/shdb_af")
    }
    ptbxl_path = os.path.join(BASE_DIR, r"dataset/ptbxl")

    all_tasks = []

    print("[*] Scanning folders and assigning Train/Val/Test splits...")

    # 1. Gather WFDB Tasks (Record-Level Splitting)
    for ds_name, ds_path in wfdb_datasets.items():
        if os.path.exists(ds_path):
            records = []
            for root, _, files in os.walk(ds_path):
                for f in files:
                    if f.endswith(".hea"):
                        records.append(os.path.join(root, f.replace(".hea", "")))
            
            # Split this specific dataset
            record_splits = get_splits(records)
            for rec in records:
                split = record_splits[rec]
                all_tasks.append(('wfdb', rec, ds_name, None, split))

    # 2. Gather PTB-XL Tasks (Patient-Level Splitting)
    ptbxl_csv = os.path.join(ptbxl_path, "ptbxl_database.csv")
    if os.path.exists(ptbxl_csv):
        df = pd.read_csv(ptbxl_csv)
        
        unique_patients = df['patient_id'].dropna().unique().tolist()
        patient_splits = get_splits(unique_patients)
        
        for _, row in df.iterrows():
            rec_path = os.path.join(ptbxl_path, row['filename_hr'])
            patient_id = row.get('patient_id')
            split = patient_splits.get(patient_id, 'train')
            
            all_tasks.append(('ptbxl', rec_path, "ptbxl", row['scp_codes'], split))

    print(f"[*] Successfully queued {len(all_tasks)} total records for processing.")
    
    if len(all_tasks) > 0:
        random.shuffle(all_tasks)
        cores = cpu_count()
        print(f"[*] Splitting workload across {cores} CPU cores...\n")
        
        chunks = chunk_list(all_tasks, cores)
        worker_args = [(i, chunk) for i, chunk in enumerate(chunks)]

        with Pool(cores) as pool:
            for w_id, counts in pool.imap_unordered(process_task_chunk, worker_args):
                print(f"[+] Core {w_id:02d} completed its chunk!")
                for (ds, split), c in counts.items():
                    print(f"    -> Wrote {c} segments for {ds} ({split})")

        print("\n=== Dataset Compilation Complete ===")
    else:
        print("[!] No records found. Please check your dataset paths.")
