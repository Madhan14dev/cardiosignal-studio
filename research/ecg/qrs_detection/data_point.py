#!/usr/bin/env python3
"""
ECG SAMPLE-LEVEL INSPECTION TOOL

Purpose:
- Visualize actual ECG signals
- Overlay QRS mask + R-peaks
- Print raw values for debugging
- Identify annotation issues

Use this BEFORE training anything serious.
"""

from pathlib import Path
import webdataset as wds
import numpy as np
import matplotlib.pyplot as plt
from glob import glob

# =========================
# CONFIG
# =========================

DATA_PATH = sorted(glob(str(Path(__file__).resolve().parent / "dataset/ecg_dataset_res_2/mitbih_af/train-*.tar")))
NUM_SAMPLES_TO_VIEW = 5

# =========================
# LOAD DATASET
# =========================

dataset = (
    wds.WebDataset(DATA_PATH)
    .decode()
)

# =========================
# VISUALIZATION FUNCTION
# =========================

def inspect_sample(sample, idx):

    ecg = sample["ecg.npy"]
    label = sample["label.cls"]
    rpeaks = sample["rpeaks.npy"]
    qrs_mask = sample["qrs_mask.npy"]
    source = sample["source.txt"]

    source = source.decode() if isinstance(source, bytes) else str(source)

    print("\n" + "="*50)
    print(f"SAMPLE {idx}")
    print("="*50)

    print(f"Signal Shape: {ecg.shape}")
    print(f"Label: {label}")
    print(f"Num R-peaks: {len(rpeaks)}")
    print(f"Source: {source}")

    print("\n--- SIGNAL STATS ---")
    print(f"Mean: {np.mean(ecg):.4f}")
    print(f"Std: {np.std(ecg):.4f}")
    print(f"Min: {np.min(ecg):.4f}")
    print(f"Max: {np.max(ecg):.4f}")

    print("\n--- FIRST 20 SIGNAL VALUES ---")
    print(ecg[:20])

    print("\n--- FIRST 20 MASK VALUES ---")
    print(qrs_mask[:20])

    print("\n--- R-PEAK POSITIONS (first 10) ---")
    print(rpeaks[:10])

    # =========================
    # PLOT
    # =========================

    plt.figure(figsize=(14, 5))

    # ECG signal
    plt.plot(ecg, label="ECG Signal", linewidth=1)

    # QRS mask overlay
    mask_scaled = qrs_mask * np.max(ecg) * 0.8
    plt.plot(mask_scaled, label="QRS Mask", alpha=0.6)

    # R-peaks
    if len(rpeaks) > 0:
        plt.scatter(rpeaks, ecg[rpeaks], color='red', label='R-peaks', s=20)

    plt.title(f"Sample {idx} | Label={label} | Peaks={len(rpeaks)}")
    plt.legend()
    plt.grid(True)

    plt.show()


# =========================
# MAIN LOOP
# =========================

count = 0

for sample in dataset:

    inspect_sample(sample, count + 1)

    count += 1

    if count >= NUM_SAMPLES_TO_VIEW:
        break
