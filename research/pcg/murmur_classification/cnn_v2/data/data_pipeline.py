from pathlib import Path
import os
import json
import pandas as pd
import logging
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
import glob

# =====================================================

# CONFIG
# =====================================================

BASE_DIR = str(Path(__file__).resolve().parents[1] / "dataset")
ROOT = os.path.join(BASE_DIR, "HS_DS")

META_OUT = os.path.join(BASE_DIR, "meta_map_nn.json")
SPLIT_OUT = os.path.join(BASE_DIR, "dataset_split_nn.json")

TARGET_SAMPLE_RATE = 2000
MAX_AUDIO_DURATION = 15

# =====================================================

# LOGGING

# =====================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def normalize_murmur(val):
    if pd.isna(val):
        return None
    v = str(val).strip().lower()
    if v in ["present", "yes", "1", "true"]:
        return 1
    if v in ["absent", "no", "0", "normal", "false"]:
        return 0
    return None

def reflect_pad_audio(y, target_len):
    if len(y) >= target_len:
        return y[:target_len]

    pad_len = target_len - len(y)
    return np.pad(y, (0, pad_len), mode='reflect')

def load_audio(path):
    y, sr = librosa.load(path, sr=TARGET_SAMPLE_RATE)

    if len(y) == 0:
        return None

    # z-score normalization
    y = (y - np.mean(y)) / (np.std(y) + 1e-6)

    target_len = TARGET_SAMPLE_RATE * MAX_AUDIO_DURATION
    y = reflect_pad_audio(y, target_len)

    return y

def process_dataset(df, src_dir, prefix,
                    file_col,
                    format_col=None,
                    folder_col=None,
                    recursive=False):

    records = []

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

            records.append({
                "path": src,
                "label": label,
                "source": prefix
            })

        except Exception as e:
            logger.error(f"{prefix} error: {e}")

    return records

def split_records(records):

    paths = [r["path"] for r in records]
    labels = [f"{r['label']}_{r['source']}" for r in records]

    train_val, test = train_test_split(
        records, test_size=0.1,
        stratify=labels,
        random_state=42
    )

    train_val_labels = [f"{r['label']}_{r['source']}" for r in train_val]

    train, val = train_test_split(
        train_val, test_size=0.111,
        stratify=train_val_labels,
        random_state=42
    )

    return {
        "train": train,
        "val": val,
        "test": test
    }

def build_meta(split_data):

    meta = {}

    for split, items in split_data.items():
        for item in items:
            key = os.path.basename(item["path"])

            meta[key] = {
                "path": item["path"],
                "label": item["label"],
                "source": item["source"],
                "split": split
            }

    return meta

def build_dataset():

    logger.info("Building dataset (record-level split, no leakage)...")

    xls = pd.ExcelFile(os.path.join(ROOT, "CAS Dataset consolidation.xlsx"))

    all_records = []

    # CIRCOR
    all_records += process_dataset(
        pd.read_excel(xls, "CIRCOR2015-HS"),
        os.path.join(ROOT, "Circor-training"),
        "circor",
        file_col="Wav_file"
    )

    # CMDS
    all_records += process_dataset(
        pd.read_excel(xls, "CMDS-HS"),
        os.path.join(ROOT, "CMDS-training"),
        "cmds",
        file_col="Heart Sound ID",
        format_col="File Format"
    )

    # BMD
    all_records += process_dataset(
        pd.read_excel(xls, "BMD-HS"),
        os.path.join(ROOT, "BMD-training"),
        "bmd",
        file_col="Wav_file",
        recursive=True
    )

    # PASCAL
    all_records += process_dataset(
        pd.read_excel(xls, "Pascal-HS"),
        os.path.join(ROOT, "Pascal-training"),
        "pascal",
        file_col="Wav_file",
        folder_col="folder_name"
    )

    # YASEAN
    all_records += process_dataset(
        pd.read_excel(xls, "Yasean-HS"),
        os.path.join(ROOT, "Yasean-training"),
        "yasean",
        file_col="Wav_file",
        folder_col="folder_name"
    )

    # Physionet
    all_records += process_dataset(
        pd.read_excel(xls, "PhysioNet2016-HS"),
        os.path.join(ROOT, "Physionet-training"),
        "Physionet",
        file_col="Wav_file",
        folder_col="folder"
    )

    logger.info(f"Total records: {len(all_records)}")

    split_data = split_records(all_records)
    meta = build_meta(split_data)

    with open(META_OUT, "w") as f:
        json.dump(meta, f, indent=2)

    with open(SPLIT_OUT, "w") as f:
        json.dump(split_data, f, indent=2)

    logger.info("Dataset build complete (no leakage, ready for training).")

if __name__ == "__main__":
    build_dataset()

