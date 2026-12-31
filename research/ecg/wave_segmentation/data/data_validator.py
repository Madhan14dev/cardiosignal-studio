from pathlib import Path
import webdataset as wds
import numpy as np
from collections import Counter
from tqdm import tqdm
import glob

# =========================================================
# CONFIG
# =========================================================

DATA_PATH = str(Path(__file__).resolve().parents[1] / "dataset/ecg_segmentation_dataset/train-*.tar")

# Expand ALL shards
shards = sorted(glob.glob(DATA_PATH))

if len(shards) == 0:
    raise RuntimeError("No shards found. Check your path.")

print(f"[INFO] Found {len(shards)} shards")

# =========================================================
# METRICS
# =========================================================

class_counts = Counter()
qrs_lengths = []
heart_rates = []
errors = 0
total = 0

# =========================================================
# DATASET
# =========================================================

dataset = (
    wds.WebDataset(shards, shardshuffle=False)
    .decode()
)

# =========================================================
# LOOP
# =========================================================

for sample in tqdm(dataset):

    try:
        ecg = sample["ecg.npy"]
        mask = sample["mask.npy"]

        # -------- SHAPE --------
        if len(ecg) != len(mask):
            errors += 1
            continue

        # -------- VALUE CHECK --------
        if np.std(ecg) < 0.05:
            continue

        # -------- CLASS DIST --------
        unique, counts = np.unique(mask, return_counts=True)
        for u, c in zip(unique, counts):
            class_counts[int(u)] += int(c)

        # -------- QRS LENGTH --------
        qrs_indices = np.where(mask == 2)[0]

        segments = []
        if len(qrs_indices) > 0:
            segments = np.split(qrs_indices, np.where(np.diff(qrs_indices) > 1)[0] + 1)
            for seg in segments:
                qrs_lengths.append(len(seg))

        # -------- HEART RATE --------
        if len(segments) > 0:
            num_qrs = len(segments)
            hr = (num_qrs / (len(ecg) / 250)) * 60
            heart_rates.append(hr)

        total += 1

    except Exception:
        errors += 1

# =========================================================
# REPORT
# =========================================================

print("\n=== DATASET VALIDATION ===")

print(f"Total Samples: {total}")
print(f"Errors: {errors}")

print("\nClass Distribution:")
total_pixels = sum(class_counts.values())
for k, v in sorted(class_counts.items()):
    print(f"Class {k}: {v/total_pixels:.3f}")

print("\nQRS Length:")
print(f"Mean: {np.mean(qrs_lengths):.2f} samples")

print("\nHeart Rate:")
print(f"Mean: {np.mean(heart_rates):.2f} BPM")
print(f"Max: {np.max(heart_rates):.2f} BPM")
