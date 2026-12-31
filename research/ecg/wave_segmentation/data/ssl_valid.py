from pathlib import Path
import webdataset as wds
import numpy as np
from tqdm import tqdm
import glob

# =========================================================
# CONFIG
# =========================================================

DATA_PATH = str(Path(__file__).resolve().parents[1] / "dataset/ecg_ssl_dataset/*/train-*.tar")

# Resolve ALL shard files explicitly
shard_list = sorted(glob.glob(DATA_PATH))

print(f"\n[INFO] Total shards found: {len(shard_list)}")

# =========================================================
# METRICS
# =========================================================

total = 0
bad_std = 0
bad_range = 0
nan_count = 0
duplicate_signals = 0

seen_hashes = set()

def hash_signal(x):
    return hash(x.tobytes())

# =========================================================
# DATASET
# =========================================================

dataset = (
    wds.WebDataset(shard_list, shardshuffle=False)
    .decode()
)

# =========================================================
# VALIDATION LOOP
# =========================================================

for sample in tqdm(dataset):

    try:
        ecg = sample["ecg.npy"]

        total += 1

        # -------- SHAPE --------
        if ecg.ndim != 1:
            continue

        # -------- NAN CHECK --------
        if np.isnan(ecg).any():
            nan_count += 1
            continue

        # -------- STD CHECK --------
        std = np.std(ecg)
        if std < 0.05:
            bad_std += 1

        # -------- RANGE CHECK --------
        if np.max(np.abs(ecg)) > 10:
            bad_range += 1

        # -------- DUPLICATE CHECK --------
        h = hash_signal(ecg)
        if h in seen_hashes:
            duplicate_signals += 1
        else:
            seen_hashes.add(h)

    except Exception:
        continue

# =========================================================
# REPORT
# =========================================================

valid = total - nan_count - bad_std - bad_range

print("\n=== SSL DATA VALIDATION ===")
print(f"Total Samples: {total}")
print(f"NaN Signals: {nan_count}")
print(f"Low Variance Signals: {bad_std}")
print(f"Extreme Range Signals: {bad_range}")
print(f"Duplicate Signals: {duplicate_signals}")

print("\n--- Ratios ---")
print(f"Valid Ratio: {valid/total:.4f}")
print(f"NaN Ratio: {nan_count/total:.4f}")
print(f"Low Variance Ratio: {bad_std/total:.4f}")
print(f"Extreme Range Ratio: {bad_range/total:.4f}")
print(f"Duplicate Ratio: {duplicate_signals/total:.4f}")
