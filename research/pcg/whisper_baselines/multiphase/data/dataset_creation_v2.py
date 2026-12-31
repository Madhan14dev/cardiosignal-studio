import os
import json
import pandas as pd
import logging
import numpy as np
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split
import glob

# =====================================================
# CONFIG
# =====================================================

BASE_DIR = "/home/hariramanan/Project/madhan/hs_model_dir_v3/hs_model_dir/dataset/"
ROOT = os.path.join(BASE_DIR, "HS_DS")

OUT_AUDIO_DIR = os.path.join(BASE_DIR, "HS_wav_dataset_fn")
os.makedirs(OUT_AUDIO_DIR, exist_ok=True)

META_OUT = os.path.join(BASE_DIR, "meta_map_fn.json")
SPLIT_OUT = os.path.join(BASE_DIR, "dataset_split_fn.json")

TARGET_SAMPLE_RATE = 2000
MAX_AUDIO_DURATION = 15
OVERLAP_RATIO = 0.5

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# =====================================================
# LABEL NORMALIZATION
# =====================================================

def normalize_murmur(val):
    if pd.isna(val):
        return None
    v = str(val).strip().lower()
    if v in ["present", "yes", "1", "true"]:
        return 1
    if v in ["absent", "no", "0", "normal", "false"]:
        return 0
    return None

# =====================================================
# REPEAT PADDING
# =====================================================

def repeat_pad_audio(y, target_len):
    if len(y) >= target_len:
        return y[:target_len]
    repeat_times = int(np.ceil(target_len / len(y)))
    y = np.tile(y, repeat_times)
    return y[:target_len]

# =====================================================
# AUDIO SPLITTING (SLIDING WINDOW)
# =====================================================

def split_audio_into_chunks(src, dst_dir, prefix):
    try:
        y, sr = librosa.load(src, sr=TARGET_SAMPLE_RATE)

        if len(y) == 0:
            return []

        y = y / (np.abs(y).max() + 1e-6)

        chunk_samples = int(TARGET_SAMPLE_RATE * MAX_AUDIO_DURATION)
        step_size = int(chunk_samples * (1 - OVERLAP_RATIO))

        total_len = len(y)
        chunks = []
        chunk_idx = 0

        base_name = os.path.splitext(os.path.basename(src))[0]

        # SHORT AUDIO → PAD
        if total_len <= chunk_samples:
            y = repeat_pad_audio(y, chunk_samples)

            chunk_name = f"{prefix}_{base_name}.wav"
            sf.write(os.path.join(dst_dir, chunk_name), y, TARGET_SAMPLE_RATE)

            return [(chunk_name, MAX_AUDIO_DURATION)]

        # LONG AUDIO → SLIDING WINDOW
        for start in range(0, total_len, step_size):
            end = start + chunk_samples
            chunk = y[start:end]

            chunk = repeat_pad_audio(chunk, chunk_samples)
            if np.std(chunk) < 0.01:
                continue
            chunk_name = f"{prefix}_{base_name}_chunk{chunk_idx}.wav"
            sf.write(os.path.join(dst_dir, chunk_name), chunk, TARGET_SAMPLE_RATE)

            chunks.append((chunk_name, MAX_AUDIO_DURATION))
            chunk_idx += 1

            if end >= total_len:
                break

        return chunks

    except Exception as e:
        logger.error(f"Error processing {src}: {e}")
        return []

# =====================================================
# ROBUST PROCESS DATASET (FIXED)
# =====================================================

def process_dataset(df, src_dir, prefix, meta,
                    file_col,
                    format_col=None,
                    folder_col=None,
                    recursive=False):

    count = 0

    for _, r in df.iterrows():
        label = normalize_murmur(r["Murmur"])
        if label is None:
            continue

        try:
            # ---------- PATH HANDLING ----------
            if recursive:
                wav = str(r[file_col]).strip()
                if not wav.endswith(".wav"):
                    wav += ".wav"

                matches = glob.glob(os.path.join(src_dir, "**", wav), recursive=True)
                src = matches[0] if matches else None

            elif format_col:
                hid = str(r[file_col]).strip()
                fmt = str(r[format_col]).strip()

                if not fmt.startswith("."):
                    fmt = "." + fmt

                src = os.path.join(src_dir, hid + fmt)

            elif folder_col:
                folder = str(r[folder_col]).strip()
                wav = str(r[file_col]).strip()
                src = os.path.join(src_dir, folder, wav)

            else:
                wav = str(r[file_col]).strip()
                src = os.path.join(src_dir, wav)

            if src is None or not os.path.isfile(src):
                continue

            # ---------- SPLIT ----------
            chunks = split_audio_into_chunks(src, OUT_AUDIO_DIR, prefix)

            for chunk_name, duration in chunks:
                meta[chunk_name] = {
                    "label": label,
                    "source": prefix,
                    "duration": duration
                }
                count += 1

        except Exception as e:
            logger.error(f"{prefix} error: {e}")

    return count

# =====================================================
# SPLIT DATASET
# =====================================================

def split_dataset(meta):
    filenames = list(meta.keys())
    strata = [f"{meta[f]['label']}_{meta[f]['source']}" for f in filenames]

    train_val, test = train_test_split(
        filenames, test_size=0.1, stratify=strata, random_state=42
    )

    train, val = train_test_split(
        train_val, test_size=0.111,
        stratify=[f"{meta[f]['label']}_{meta[f]['source']}" for f in train_val],
        random_state=42
    )

    return {
        "train": {f: meta[f] for f in train},
        "val": {f: meta[f] for f in val},
        "test": {f: meta[f] for f in test}
    }

# =====================================================
# MAIN
# =====================================================

def build_dataset():
    logger.info("Building dataset with sliding window + repeat padding...")

    meta = {}
    xls = pd.ExcelFile(os.path.join(ROOT, "CAS Dataset consolidation.xlsx"))

    total = 0

    # CIRCOR
    total += process_dataset(
        pd.read_excel(xls, "CIRCOR2015-HS"),
        os.path.join(ROOT, "Circor-training"),
        "circor", meta,
        file_col="Wav_file"
    )

    # CMDS
    total += process_dataset(
        pd.read_excel(xls, "CMDS-HS"),
        os.path.join(ROOT, "CMDS-training"),
        "cmds", meta,
        file_col="Heart Sound ID",
        format_col="File Format"
    )

    # BMD
    total += process_dataset(
        pd.read_excel(xls, "BMD-HS"),
        os.path.join(ROOT, "BMD-training"),
        "bmd", meta,
        file_col="Wav_file",
        recursive=True
    )

    # PASCAL
    total += process_dataset(
        pd.read_excel(xls, "Pascal-HS"),
        os.path.join(ROOT, "Pascal-training"),
        "pascal", meta,
        file_col="Wav_file",
        folder_col="folder_name"
    )

    # YASEAN
    total += process_dataset(
        pd.read_excel(xls, "Yasean-HS"),
        os.path.join(ROOT, "Yasean-training"),
        "yasean", meta,
        file_col="Wav_file",
        folder_col="folder_name"
    )

    logger.info(f"Total samples: {total}")

    with open(META_OUT, "w") as f:
        json.dump(meta, f, indent=2)

    split_data = split_dataset(meta)

    with open(SPLIT_OUT, "w") as f:
        json.dump(split_data, f, indent=2)

    logger.info("Dataset build complete!")

# =====================================================
# RUN
# =====================================================

if __name__ == "__main__":
    build_dataset()