# #!/usr/bin/env python3

# import os
# import json
# import glob
# import random
# import logging
# from typing import List, Dict

# import numpy as np
# import wfdb
# import webdataset as wds
# from tqdm import tqdm
# from scipy.signal import resample_poly

# # =========================================================
# # CONFIG
# # =========================================================

# BASE_DIR = "/home/madhan/cas/ecg_tcp_model"
# QTDB_DIR = os.path.join(BASE_DIR, "dataset/qtdb")
# LUDB_DIR = os.path.join(BASE_DIR, "dataset/ludb")
# OUT_DIR  = os.path.join(BASE_DIR, "dataset/ecg_segmentation_dataset")

# TARGET_FS = 250
# WINDOW_SEC = 6
# WINDOW = TARGET_FS * WINDOW_SEC
# STRIDE = WINDOW // 2

# SHARD_SIZE = 2048
# RANDOM_SEED = 42

# SPLIT_RATIO = {"train": 0.9, "val": 0.05, "test": 0.05}

# random.seed(RANDOM_SEED)
# os.makedirs(OUT_DIR, exist_ok=True)

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger("SEG_PIPELINE")

# LABEL_BG, LABEL_P, LABEL_QRS, LABEL_T = 0,1,2,3

# # =========================================================
# # UTILS
# # =========================================================

# def split_records(records: List[str]) -> Dict[str, str]:
#     records = sorted(records)
#     random.shuffle(records)

#     n = len(records)
#     t = int(n * SPLIT_RATIO["train"])
#     v = t + int(n * SPLIT_RATIO["val"])

#     split = {}
#     for r in records[:t]: split[r] = "train"
#     for r in records[t:v]: split[r] = "val"
#     for r in records[v:]: split[r] = "test"
#     return split


# def choose_lead_index(record):
#     names = [s.upper() for s in record.sig_name]
#     for p in ["MLII", "II", "ECG1"]:
#         if p in names:
#             return names.index(p)
#     return 0


# def resample(sig, fs):
#     if fs == TARGET_FS:
#         return sig
#     return resample_poly(sig, TARGET_FS, fs)


# def normalize(sig):
#     sig = np.nan_to_num(sig)
#     return (sig - np.mean(sig)) / (np.std(sig) + 1e-6)


# def build_windows(sig, mask):
#     for i in range(0, len(sig) - WINDOW + 1, STRIDE):
#         yield sig[i:i+WINDOW], mask[i:i+WINDOW], i


# # =========================================================
# # QTDB MASK (CORRECT)
# # =========================================================

# def load_qtdb_ann(rec):
#     for name in ["pu", "q1c", "qt1"]:
#         try:
#             return wfdb.rdann(rec, name)
#         except:
#             continue
#     return None


# def build_qtdb_mask(sig_len, ann, fs):
#     mask = np.zeros(sig_len, dtype=np.int8)
#     if ann is None:
#         return mask

#     scale = TARGET_FS / fs

#     for s, sym in zip(ann.sample, ann.symbol):
#         idx = int(s * scale)

#         if sym in ["N", "R", "L", "V"]:
#             start = max(0, idx-12)
#             end = min(sig_len, idx+12)

#             if (end - start) >= 6:   # 🔥 minimum physiological constraint
#                 mask[start:end] = LABEL_QRS
#         elif sym == "p":
#             mask[max(0, idx-12):min(sig_len, idx+12)] = LABEL_P
#         elif sym == "t":
#             mask[max(0, idx-20):min(sig_len, idx+20)] = LABEL_T

#     return mask


# # =========================================================
# # LUDB MASK (SAFE FALLBACK)
# # =========================================================

# def build_ludb_mask(sig_len, ann, fs):
#     mask = np.zeros(sig_len, dtype=np.int8)
#     if ann is None:
#         return mask

#     scale = TARGET_FS / fs

#     for s, sym in zip(ann.sample, ann.symbol):
#         idx = int(s * scale)

#         if sym in ["N", "R", "L", "V"]:
#             start = max(0, idx-12)
#             end = min(sig_len, idx+12)

#             if (end - start) >= 6:   # 🔥 minimum physiological constraint
#                 mask[start:end] = LABEL_QRS

#     return mask


# # =========================================================
# # WRITER
# # =========================================================

# class Writer:
#     def __init__(self, split):
#         pattern = os.path.join(OUT_DIR, f"{split}-%06d.tar")
#         self.writer = wds.ShardWriter(f"file:{pattern}", maxcount=SHARD_SIZE)

#     def write(self, sample):
#         self.writer.write(sample)

#     def close(self):
#         self.writer.close()


# # =========================================================
# # PROCESS
# # =========================================================

# def process_qtdb(records, split_map, writers):

#     for rec in tqdm(records):
#         try:
#             record = wfdb.rdrecord(rec)
#             ann = load_qtdb_ann(rec)

#             if ann is None:
#                 continue

#             lead = choose_lead_index(record)
#             sig = record.p_signal[:, lead]

#             sig = normalize(resample(sig, record.fs))
#             mask = build_qtdb_mask(len(sig), ann, record.fs)

#             # Only annotated regions
#             if np.sum(mask) == 0:
#                 continue

#             for i, (x, m, start) in enumerate(build_windows(sig, mask)):

#                 if np.sum(m) == 0:
#                     continue

#                 key = f"qtdb_{os.path.basename(rec)}_{i:06d}"

#                 writers[split_map[rec]].write({
#                     "__key__": key,
#                     "ecg.npy": x.astype(np.float32),
#                     "mask.npy": m.astype(np.int8),
#                     "meta.json": json.dumps({"dataset": "qtdb"})
#                 })

#         except Exception as e:
#             logger.warning(f"QTDB fail {rec}: {e}")


# def process_ludb(records, split_map, writers):

#     for rec in tqdm(records):
#         try:
#             record = wfdb.rdrecord(rec)

#             try:
#                 ann = wfdb.rdann(rec, "atr")
#             except:
#                 continue

#             lead = choose_lead_index(record)
#             sig = record.p_signal[:, lead]

#             sig = normalize(resample(sig, record.fs))
#             mask = build_ludb_mask(len(sig), ann, record.fs)

#             if np.sum(mask) < 50:
#                 continue

#             for i, (x, m, start) in enumerate(build_windows(sig, mask)):

#                 if np.sum(m) == 0:
#                     continue

#                 key = f"ludb_{os.path.basename(rec)}_{i:06d}"

#                 writers[split_map[rec]].write({
#                     "__key__": key,
#                     "ecg.npy": x.astype(np.float32),
#                     "mask.npy": m.astype(np.int8),
#                     "meta.json": json.dumps({"dataset": "ludb"})
#                 })

#         except Exception as e:
#             logger.warning(f"LUDB fail {rec}: {e}")


# # =========================================================
# # MAIN
# # =========================================================

# def find_records(root):
#     return [f[:-4] for f in glob.glob(os.path.join(root, "**/*.hea"), recursive=True)]


# def build():

#     qtdb = find_records(QTDB_DIR)
#     ludb = find_records(LUDB_DIR)

#     logger.info(f"QTDB: {len(qtdb)} | LUDB: {len(ludb)}")

#     qtdb_split = split_records(qtdb)
#     ludb_split = split_records(ludb)

#     writers = {
#         "train": Writer("train"),
#         "val": Writer("val"),
#         "test": Writer("test")
#     }

#     process_qtdb(qtdb, qtdb_split, writers)
#     process_ludb(ludb, ludb_split, writers)

#     for w in writers.values():
#         w.close()

#     logger.info("DATASET BUILD COMPLETE")


# if __name__ == "__main__":
#     build()

#!/usr/bin/env python3
# =========================================================
# FINAL FIXED ECG SEGMENTATION PREPROCESS PIPELINE
# =========================================================
# Fixes applied:
# ✔ QRS cleaning AFTER windowing (critical)
# ✔ Remove fragmented segments (<6 samples)
# ✔ Cap max QRS width
# ✔ Balanced sampling (reduce BG dominance)
# ✔ Preserve negative samples (controlled)
# ✔ Robust mask generation
# =========================================================

# import os
# import json
# import glob
# import random
# import logging
# from typing import List, Dict

# import numpy as np
# import wfdb
# import webdataset as wds
# from tqdm import tqdm
# from scipy.signal import resample_poly


# # =========================================================
# # CONFIG
# # =========================================================

# BASE_DIR = "/home/madhan/cas/ecg_tcp_model"
# QTDB_DIR = os.path.join(BASE_DIR, "dataset/qtdb")
# LUDB_DIR = os.path.join(BASE_DIR, "dataset/ludb")
# OUT_DIR  = os.path.join(BASE_DIR, "dataset/ecg_segmentation_dataset_v2")

# TARGET_FS = 250
# WINDOW_SEC = 6
# WINDOW = TARGET_FS * WINDOW_SEC
# STRIDE = WINDOW // 2

# SHARD_SIZE = 2048
# RANDOM_SEED = 42

# SPLIT_RATIO = {"train": 0.9, "val": 0.05, "test": 0.05}

# random.seed(RANDOM_SEED)
# os.makedirs(OUT_DIR, exist_ok=True)

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger("SEG_PIPELINE")

# LABEL_BG, LABEL_P, LABEL_QRS, LABEL_T = 0, 1, 2, 3


# # =========================================================
# # UTILS
# # =========================================================

# def split_records(records: List[str]) -> Dict[str, str]:
#     records = sorted(records)
#     random.shuffle(records)

#     n = len(records)
#     t = int(n * SPLIT_RATIO["train"])
#     v = t + int(n * SPLIT_RATIO["val"])

#     split = {}
#     for r in records[:t]: split[r] = "train"
#     for r in records[t:v]: split[r] = "val"
#     for r in records[v:]: split[r] = "test"
#     return split


# def choose_lead_index(record):
#     names = [s.upper() for s in record.sig_name]
#     for p in ["MLII", "II", "ECG1"]:
#         if p in names:
#             return names.index(p)
#     return 0


# def resample(sig, fs):
#     if fs == TARGET_FS:
#         return sig
#     return resample_poly(sig, TARGET_FS, fs)


# def normalize(sig):
#     sig = np.nan_to_num(sig)
#     return (sig - np.mean(sig)) / (np.std(sig) + 1e-6)


# def build_windows(sig, mask):
#     for i in range(0, len(sig) - WINDOW + 1, STRIDE):
#         yield sig[i:i+WINDOW], mask[i:i+WINDOW], i


# # =========================================================
# # SEGMENT CLEANING (WINDOW LEVEL — CRITICAL)
# # =========================================================

# def clean_qrs_segments(mask):

#     qrs_idx = np.where(mask == LABEL_QRS)[0]

#     if len(qrs_idx) == 0:
#         return mask

#     segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)

#     for seg in segments:
#         if len(seg) < 6:   # remove noisy fragments
#             mask[seg] = LABEL_BG

#     return mask


# def validate_window(mask):

#     qrs_idx = np.where(mask == LABEL_QRS)[0]

#     if len(qrs_idx) == 0:
#         return True  # allow negatives (controlled later)

#     segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)

#     for seg in segments:
#         if len(seg) < 6:
#             return False

#     return True


# # =========================================================
# # MASK BUILDERS
# # =========================================================

# def build_qtdb_mask(sig_len, ann, fs):

#     mask = np.zeros(sig_len, dtype=np.int8)
#     if ann is None:
#         return mask

#     scale = TARGET_FS / fs

#     for s, sym in zip(ann.sample, ann.symbol):
#         idx = int(s * scale)

#         if sym in ["N", "R", "L", "V"]:

#             start = max(0, idx - 12)
#             end = min(sig_len, idx + 12)

#             # cap width
#             if (end - start) > 30:
#                 end = start + 30

#             if (end - start) >= 6:
#                 mask[start:end] = LABEL_QRS

#         elif sym == "p":
#             mask[max(0, idx-12):min(sig_len, idx+12)] = LABEL_P

#         elif sym == "t":
#             mask[max(0, idx-20):min(sig_len, idx+20)] = LABEL_T

#     return mask


# def build_ludb_mask(sig_len, ann, fs):

#     mask = np.zeros(sig_len, dtype=np.int8)
#     if ann is None:
#         return mask

#     scale = TARGET_FS / fs

#     for s, sym in zip(ann.sample, ann.symbol):
#         idx = int(s * scale)

#         if sym in ["N", "R", "L", "V"]:

#             start = max(0, idx - 12)
#             end = min(sig_len, idx + 12)

#             if (end - start) > 30:
#                 end = start + 30

#             if (end - start) >= 6:
#                 mask[start:end] = LABEL_QRS

#     return mask


# # =========================================================
# # WRITER
# # =========================================================

# class Writer:
#     def __init__(self, split):
#         pattern = os.path.join(OUT_DIR, f"{split}-%06d.tar")
#         self.writer = wds.ShardWriter(f"file:{pattern}", maxcount=SHARD_SIZE)

#     def write(self, sample):
#         self.writer.write(sample)

#     def close(self):
#         self.writer.close()


# # =========================================================
# # PROCESS QTDB
# # =========================================================

# def process_qtdb(records, split_map, writers):

#     for rec in tqdm(records):

#         try:
#             record = wfdb.rdrecord(rec)
#             ann = None

#             for name in ["pu", "q1c", "qt1"]:
#                 try:
#                     ann = wfdb.rdann(rec, name)
#                     break
#                 except:
#                     continue

#             if ann is None:
#                 continue

#             lead = choose_lead_index(record)
#             sig = record.p_signal[:, lead]

#             sig = normalize(resample(sig, record.fs))
#             mask = build_qtdb_mask(len(sig), ann, record.fs)

#             for i, (x, m, start) in enumerate(build_windows(sig, mask)):

#                 # -------- CLEAN AFTER WINDOW --------
#                 m = clean_qrs_segments(m)

#                 # second pass to split oversized segments
#                 qrs_idx = np.where(m == LABEL_QRS)[0]
#                 if len(qrs_idx) > 0:
#                     segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
#                     for seg in segments:
#                         if len(seg) > 35:   # 🔥 new cap
#                             mid = seg[len(seg) // 2]
#                             m[seg] = LABEL_BG
#                             m[mid-15:mid+15] = LABEL_QRS

#                 if not validate_window(m):
#                     continue

#                 # -------- BALANCE --------
#                 qrs_ratio = np.mean(m == LABEL_QRS)

#                 if qrs_ratio < 0.03 and random.random() > 0.2:
#                     continue

#                 key = f"qtdb_{os.path.basename(rec)}_{i:06d}"

#                 writers[split_map[rec]].write({
#                     "__key__": key,
#                     "ecg.npy": x.astype(np.float32),
#                     "mask.npy": m.astype(np.int8),
#                     "meta.json": json.dumps({"dataset": "qtdb"})
#                 })

#         except Exception as e:
#             logger.warning(f"QTDB fail {rec}: {e}")


# # =========================================================
# # PROCESS LUDB
# # =========================================================

# def process_ludb(records, split_map, writers):

#     for rec in tqdm(records):

#         try:
#             record = wfdb.rdrecord(rec)

#             try:
#                 ann = wfdb.rdann(rec, "atr")
#             except:
#                 continue

#             lead = choose_lead_index(record)
#             sig = record.p_signal[:, lead]

#             sig = normalize(resample(sig, record.fs))
#             mask = build_ludb_mask(len(sig), ann, record.fs)

#             for i, (x, m, start) in enumerate(build_windows(sig, mask)):

#                 m = clean_qrs_segments(m)

#                 # second pass to split oversized segments
#                 qrs_idx = np.where(m == LABEL_QRS)[0]
#                 if len(qrs_idx) > 0:
#                     segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
#                     for seg in segments:
#                         if len(seg) > 35:   # 🔥 new cap
#                             mid = seg[len(seg) // 2]
#                             m[seg] = LABEL_BG
#                             m[mid-15:mid+15] = LABEL_QRS

#                 if not validate_window(m):
#                     continue

#                 if np.sum(m) < 10:
#                     continue

#                 qrs_ratio = np.mean(m == LABEL_QRS)

#                 if qrs_ratio < 0.03 and random.random() > 0.2:
#                     continue

#                 key = f"ludb_{os.path.basename(rec)}_{i:06d}"

#                 writers[split_map[rec]].write({
#                     "__key__": key,
#                     "ecg.npy": x.astype(np.float32),
#                     "mask.npy": m.astype(np.int8),
#                     "meta.json": json.dumps({"dataset": "ludb"})
#                 })

#         except Exception as e:
#             logger.warning(f"LUDB fail {rec}: {e}")


# # =========================================================
# # MAIN
# # =========================================================

# def find_records(root):
#     return [f[:-4] for f in glob.glob(os.path.join(root, "**/*.hea"), recursive=True)]


# def build():

#     qtdb = find_records(QTDB_DIR)
#     ludb = find_records(LUDB_DIR)

#     logger.info(f"QTDB: {len(qtdb)} | LUDB: {len(ludb)}")

#     qtdb_split = split_records(qtdb)
#     ludb_split = split_records(ludb)

#     writers = {
#         "train": Writer("train"),
#         "val": Writer("val"),
#         "test": Writer("test")
#     }

#     process_qtdb(qtdb, qtdb_split, writers)
#     process_ludb(ludb, ludb_split, writers)

#     for w in writers.values():
#         w.close()

#     logger.info("DATASET BUILD COMPLETE")


# if __name__ == "__main__":
#     build()


#!/usr/bin/env python3
# =========================================================
# FINAL FIXED ECG SEGMENTATION PREPROCESS PIPELINE
# =========================================================
# Critical fixes for LUDB:
# ✔ LUDB uses boundary annotations (.i, .ii, .v1, etc), NOT beat centers
# ✔ Load lead-specific annotation files that match chosen lead
# ✔ Parse onset/offset pairs (not beat points with ±window)
# ✔ Remove fragmented segments (<6 samples)
# ✔ Cap max QRS width
# ✔ Balanced sampling (reduce BG dominance)
# =========================================================

from pathlib import Path
import os
import json
import glob
import random
import logging
from typing import List, Dict, Tuple, Optional

import numpy as np
import wfdb
import webdataset as wds
from tqdm import tqdm
from scipy.signal import resample_poly

# =========================================================
# CONFIG
# =========================================================

BASE_DIR = str(Path(__file__).resolve().parents[1])
QTDB_DIR = os.path.join(BASE_DIR, "dataset/qtdb")
LUDB_DIR = os.path.join(BASE_DIR, "dataset/ludb")
OUT_DIR  = os.path.join(BASE_DIR, "dataset/ecg_segmentation_dataset_testing")

TARGET_FS = 250
WINDOW_SEC = 6
WINDOW = TARGET_FS * WINDOW_SEC
STRIDE = WINDOW // 2

SHARD_SIZE = 2048  # Small enough to ensure writing happens during development
RANDOM_SEED = 42

SPLIT_RATIO = {"train": 0.9, "val": 0.05, "test": 0.05}

random.seed(RANDOM_SEED)
os.makedirs(OUT_DIR, exist_ok=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("SEG_PIPELINE")

LABEL_BG, LABEL_P, LABEL_QRS, LABEL_T = 0, 1, 2, 3

# LUDB lead mapping: signal name -> annotation file extension
LEAD_TO_ANN = {
    "I": "i", "II": "ii", "III": "iii",
    "AVR": "avr", "AVL": "avl", "AVF": "avf",
    "V1": "v1", "V2": "v2", "V3": "v3", "V4": "v4", "V5": "v5", "V6": "v6",
}

# =========================================================
# UTILS
# =========================================================

def split_records(records: List[str]) -> Dict[str, str]:
    records = sorted(records)
    random.shuffle(records)

    n = len(records)
    t = int(n * SPLIT_RATIO["train"])
    v = t + int(n * SPLIT_RATIO["val"])

    split = {}
    for r in records[:t]:
        split[r] = "train"
    for r in records[t:v]:
        split[r] = "val"
    for r in records[v:]:
        split[r] = "test"
    return split


def choose_lead_index(record) -> Tuple[int, str]:
    """
    Choose best lead and return (index, lead_name_uppercase)
    For LUDB: prefer leads that have annotation files
    """
    names = [s.upper() for s in record.sig_name]
    
    # Try preferred leads in order
    for p in ["II", "I", "V2", "V3", "V4", "V5", "V1", "V6", "III", "AVR", "AVL", "AVF"]:
        if p in names:
            idx = names.index(p)
            return idx, p
    
    # Fallback: use first lead
    return 0, names[0] if names else "UNKNOWN"


def get_ludb_annotation_ext(lead_name: str) -> Optional[str]:
    """Map lead name to LUDB annotation file extension"""
    lead_upper = lead_name.upper()
    return LEAD_TO_ANN.get(lead_upper, None)


def resample(sig, fs):
    if fs == TARGET_FS:
        return sig
    return resample_poly(sig, TARGET_FS, fs)


def normalize(sig):
    sig = np.nan_to_num(sig)
    return (sig - np.mean(sig)) / (np.std(sig) + 1e-6)


def build_windows(sig, mask):
    for i in range(0, len(sig) - WINDOW + 1, STRIDE):
        yield sig[i:i+WINDOW], mask[i:i+WINDOW], i


# =========================================================
# SEGMENT CLEANING (WINDOW LEVEL)
# =========================================================

def clean_qrs_segments(mask):
    """Remove fragmented QRS segments < 6 samples"""
    qrs_idx = np.where(mask == LABEL_QRS)[0]

    if len(qrs_idx) == 0:
        return mask

    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)

    for seg in segments:
        if len(seg) < 6:  # remove noisy fragments
            mask[seg] = LABEL_BG

    return mask


def validate_window(mask):
    """Check if window contains valid (non-fragmented) segments"""
    qrs_idx = np.where(mask == LABEL_QRS)[0]

    if len(qrs_idx) == 0:
        return True  # allow negatives (controlled later)

    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)

    for seg in segments:
        if len(seg) < 6:
            return False

    return True


# =========================================================
# MASK BUILDERS
# =========================================================

def build_qtdb_mask(sig_len, ann, fs):
    """
    QTDB: beat-based annotations (point + symbol)
    Mark ±12 samples around beat center for QRS,
    ±12 for P, ±20 for T
    """
    mask = np.zeros(sig_len, dtype=np.int8)
    if ann is None:
        return mask

    scale = TARGET_FS / fs

    for s, sym in zip(ann.sample, ann.symbol):
        idx = int(s * scale)

        if sym in ["N", "R", "L", "V"]:
            start = max(0, idx - 12)
            end = min(sig_len, idx + 12)

            # cap width
            if (end - start) > 30:
                end = start + 30

            if (end - start) >= 6:
                mask[start:end] = LABEL_QRS

        elif sym == "p":
            mask[max(0, idx-12):min(sig_len, idx+12)] = LABEL_P

        elif sym == "t":
            mask[max(0, idx-20):min(sig_len, idx+20)] = LABEL_T

    return mask


def build_ludb_mask(sig_len, ann, fs):
    """
    LUDB: boundary-based annotations with explicit onset/offset markers
    Format: '(' (onset) → wave_type ('p'|'N'|'t') → ')' (offset)
    Each triplet defines a region boundary.
    """
    mask = np.zeros(sig_len, dtype=np.int8)
    if ann is None or len(ann.sample) == 0:
        return mask

    scale = TARGET_FS / fs
    # label_map = {"p": LABEL_P, "N": LABEL_QRS, "t": LABEL_T}
    label_map = {
        "p": LABEL_P,
        "P": LABEL_P,
        "N": LABEL_QRS,
        "n": LABEL_QRS,
        "t": LABEL_T,
        "T": LABEL_T
    }
    
    # Parse triplets: (onset_marker, wave_type, offset_marker)
    i = 0
    while i < len(ann.symbol):
        # Look for pattern: '(' → wave_type → ')'
        if (i + 2 < len(ann.symbol) and 
            ann.symbol[i] == '(' and 
            ann.symbol[i + 2] == ')'):
            
            # wave_type = ann.symbol[i + 1].lower()
            wave_type = ann.symbol[i + 1]
            
            if wave_type in label_map:
                # Get sample indices, scaled to TARGET_FS
                onset_idx = int(ann.sample[i] * scale)
                offset_idx = int(ann.sample[i + 2] * scale)
                
                # Clamp to signal bounds
                onset_idx = max(0, min(sig_len - 1, onset_idx))
                offset_idx = max(0, min(sig_len - 1, offset_idx))
                
                # Ensure valid region (at least 3 samples)
                if offset_idx > onset_idx and (offset_idx - onset_idx) >= 3:
                    label = label_map[wave_type]
                    mask[onset_idx:offset_idx+1] = label
            
            i += 3  # Skip the triplet
        else:
            i += 1  # Skip malformed/unexpected symbols

    return mask


# =========================================================
# WRITER
# =========================================================

class Writer:
    def __init__(self, split):
        pattern = os.path.join(OUT_DIR, f"{split}-%06d.tar")
        self.writer = wds.ShardWriter(f"file:{pattern}", maxcount=SHARD_SIZE)

    def write(self, sample):
        self.writer.write(sample)

    def close(self):
        self.writer.close()


# =========================================================
# PROCESS QTDB
# =========================================================

def process_qtdb(records, split_map, writers):
    """Process QTDB records with beat-based annotations"""
    
    success_count = 0
    fail_count = 0
    
    for rec in tqdm(records, desc="QTDB"):

        try:
            record = wfdb.rdrecord(rec)
            ann = None

            # Try multiple annotation types
            for name in ["pu", "q1c", "qt1"]:
                try:
                    ann = wfdb.rdann(rec, name)
                    break
                except:
                    continue

            if ann is None:
                fail_count += 1
                continue

            lead_idx, lead_name = choose_lead_index(record)
            sig = record.p_signal[:, lead_idx]

            sig = normalize(resample(sig, record.fs))
            mask = build_qtdb_mask(len(sig), ann, record.fs)

            # Skip if no annotations
            if np.sum(mask) == 0:
                fail_count += 1
                continue

            window_count = 0
            for i, (x, m, start) in enumerate(build_windows(sig, mask)):

                # Clean after windowing
                m = clean_qrs_segments(m)

                # Cap oversized segments
                qrs_idx = np.where(m == LABEL_QRS)[0]
                if len(qrs_idx) > 0:
                    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
                    for seg in segments:
                        if len(seg) > 35:
                            mid = seg[len(seg) // 2]
                            m[seg] = LABEL_BG
                            m[mid-15:mid+15] = LABEL_QRS

                if not validate_window(m):
                    continue

                # Balance: reduce negative-heavy windows
                qrs_ratio = np.mean(m == LABEL_QRS)
                if qrs_ratio < 0.03 and random.random() > 0.2:
                    continue

                key = f"qtdb_{os.path.basename(rec)}_{i:06d}"

                writers[split_map[rec]].write({
                    "__key__": key,
                    "ecg.npy": x.astype(np.float32),
                    "mask.npy": m.astype(np.int8),
                    "meta.json": json.dumps({"dataset": "qtdb", "lead": lead_name})
                })
                
                window_count += 1

            if window_count > 0:
                success_count += 1

        except Exception as e:
            logger.debug(f"QTDB fail {rec}: {e}")
            fail_count += 1

    logger.info(f"QTDB: {success_count} records processed, {fail_count} failures")


# =========================================================
# PROCESS LUDB
# =========================================================

def process_ludb(records, split_map, writers):
    """Process LUDB records with boundary-based annotations per lead"""
    
    success_count = 0
    fail_count = 0
    no_annotation = 0
    no_ext = 0
    empty_mask = 0
    validation_fail = 0
    
    for rec in tqdm(records, desc="LUDB"):

        try:
            record = wfdb.rdrecord(rec)
            
            # Choose lead and get annotation file extension
            lead_idx, lead_name = choose_lead_index(record)
            ann_ext = get_ludb_annotation_ext(lead_name)
            
            if ann_ext is None:
                no_ext += 1
                logger.warning(f"LUDB no ext mapping for lead '{lead_name}': {rec} (available: {record.sig_name})")
                continue
            
            # Load lead-specific annotations
            try:
                ann = wfdb.rdann(rec, ann_ext)
            except Exception as e:
                no_annotation += 1
                logger.debug(f"LUDB no annotations {rec}.{ann_ext}: {e}")
                continue

            sig = record.p_signal[:, lead_idx]
            sig = normalize(resample(sig, record.fs))
            mask = build_ludb_mask(len(sig), ann, record.fs)

            # Skip if no annotations created
            if np.sum(mask) == 0:
                empty_mask += 1
                logger.warning(f"LUDB empty mask {rec}.{ann_ext} (lead {lead_name}): {len(ann.sample)} ann samples")
                continue

            window_count = 0
            rejected_validation = 0
            rejected_min_ann = 0
            rejected_balance = 0
            
            for i, (x, m, start) in enumerate(build_windows(sig, mask)):

                # Clean after windowing
                m = clean_qrs_segments(m)

                # Cap oversized segments
                qrs_idx = np.where(m == LABEL_QRS)[0]
                if len(qrs_idx) > 0:
                    segments = np.split(qrs_idx, np.where(np.diff(qrs_idx) > 1)[0] + 1)
                    for seg in segments:
                        if len(seg) > 35:
                            mid = seg[len(seg) // 2]
                            m[seg] = LABEL_BG
                            m[mid-15:mid+15] = LABEL_QRS

                if not validate_window(m):
                    rejected_validation += 1
                    continue

                # Require minimum annotation
                ann_sum = np.sum(m)
                if ann_sum < 10:
                    rejected_min_ann += 1
                    continue

                # NOTE: Balance sampling removed for LUDB. Sparse annotations (P+T without QRS)
                # are valid data, not noise. QTDB has beat-centric data; LUDB has wave-centric.
                # Both deserve to be included.

                key = f"ludb_{os.path.basename(rec)}_{i:06d}"

                writers[split_map[rec]].write({
                    "__key__": key,
                    "ecg.npy": x.astype(np.float32),
                    "mask.npy": m.astype(np.int8),
                    "meta.json": json.dumps({
                        "dataset": "ludb",
                        "lead": lead_name,
                        "annotation_ext": ann_ext
                    })
                })
                
                window_count += 1

            if window_count > 0:
                success_count += 1
            else:
                # Record produced signal + mask but NO valid windows
                total_windows = len(sig) // STRIDE
                print(f"[ZERO_WINDOWS] {rec}.{ann_ext} | total_windows={total_windows} | mask_sum={np.sum(mask)} | ann_samples={len(ann.sample)} | rej_val={rejected_validation} | rej_min={rejected_min_ann} | rej_bal={rejected_balance}")

        except Exception as e:
            logger.debug(f"LUDB fail {rec}: {e}")
            fail_count += 1

    print(f"\n=== LUDB FINAL ===")
    print(f"Success: {success_count} | No mapping: {no_ext} | No file: {no_annotation} | Empty mask: {empty_mask} | Val fail: {validation_fail} | Exceptions: {fail_count}")
    print(f"Total records: {len(records)} | Unaccounted: {len(records) - success_count - no_ext - no_annotation - empty_mask - fail_count}")
    logger.info(f"LUDB: {success_count} success | {no_ext} no mapping | {no_annotation} no file | {empty_mask} empty mask | {validation_fail} validation fail | {fail_count} exceptions")


# =========================================================
# MAIN
# =========================================================

def find_records(root):
    """Find all .hea files and return base names (without extension)"""
    return [f[:-4] for f in glob.glob(os.path.join(root, "**/*.hea"), recursive=True)]


def build():

    qtdb = find_records(QTDB_DIR)
    ludb = find_records(LUDB_DIR)

    logger.info(f"Found QTDB: {len(qtdb)} records | LUDB: {len(ludb)} records")
    
    # ===== INSPECT FIRST LUDB RECORD =====
    if ludb:
        rec = ludb[0]
        try:
            record = wfdb.rdrecord(rec)
            lead_idx, lead_name = choose_lead_index(record)
            ann_ext = get_ludb_annotation_ext(lead_name)
            ann = wfdb.rdann(rec, ann_ext)
            
            print("\n" + "="*80)
            print(f"LUDB ANNOTATION INSPECTION: {rec}")
            print(f"Lead selected: {lead_name} (ext: .{ann_ext})")
            print(f"Total annotations: {len(ann.sample)}")
            print(f"\nFirst 50 annotations (sample, symbol):")
            for i, (s, sym) in enumerate(zip(ann.sample[:50], ann.symbol[:50])):
                print(f"  {i:2d}: sample={s:5d} | symbol='{sym}'")
            print("="*80 + "\n")
        except Exception as e:
            print(f"Could not inspect: {e}\n")

    qtdb_split = split_records(qtdb)
    ludb_split = split_records(ludb)

    writers = {
        "train": Writer("train"),
        "val": Writer("val"),
        "test": Writer("test")
    }

    process_qtdb(qtdb, qtdb_split, writers)
    process_ludb(ludb, ludb_split, writers)

    for w in writers.values():
        w.close()

    logger.info("DATASET BUILD COMPLETE")


if __name__ == "__main__":
    build()
