# =====================================================
# INFERENCE DIAGNOSTICS SCRIPT
# =====================================================
# Purpose:
# 1. Inspect label quality (QTDB approximation artifacts)
# 2. Quantify class imbalance
# 3. Visual sanity check (optional plotting)
#
# Output:
# - Class distribution
# - Segment statistics (QRS length, counts)
# - Sample-level inspection
# - Optional plots
# =====================================================

import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

from utils.config import CFG
from data.seg_dataset import build_loader


# =====================================================
# CONFIG
# =====================================================

PLOT_SAMPLES = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =====================================================
# CLASS DISTRIBUTION
# =====================================================

def compute_class_distribution(loader):

    class_counts = torch.zeros(CFG.num_classes)

    for ecg, mask in tqdm(loader, desc="Class Distribution"):

        mask = mask.view(-1)

        for c in range(CFG.num_classes):
            class_counts[c] += (mask == c).sum()

    total = class_counts.sum()

    dist = class_counts / total

    print("\n=== CLASS DISTRIBUTION ===")
    for i, d in enumerate(dist):
        print(f"Class {i}: {d:.4f}")

    return dist


# =====================================================
# QRS SEGMENT ANALYSIS
# =====================================================

def analyze_qrs_segments(loader):

    lengths = []
    counts = []

    for ecg, mask in tqdm(loader, desc="QRS Analysis"):

        mask = mask.cpu().numpy()

        for m in mask:

            qrs = np.where(m == CFG.qrs_class)[0]

            if len(qrs) == 0:
                continue

            segments = np.split(qrs, np.where(np.diff(qrs) > 1)[0] + 1)

            counts.append(len(segments))

            for seg in segments:
                lengths.append(len(seg))

    print("\n=== QRS SEGMENTS ===")
    print(f"Avg segments per sample: {np.mean(counts):.2f}")
    print(f"Avg QRS length: {np.mean(lengths):.2f}")
    print(f"Min length: {np.min(lengths)}")
    print(f"Max length: {np.max(lengths)}")


# =====================================================
# SAMPLE VISUALIZATION
# =====================================================

def visualize_samples(loader):

    print("\n=== VISUAL INSPECTION ===")

    shown = 0

    for ecg, mask in loader:

        ecg = ecg.cpu().numpy()
        mask = mask.cpu().numpy()

        for i in range(ecg.shape[0]):

            if shown >= PLOT_SAMPLES:
                return

            signal = ecg[i][0]
            m = mask[i]

            plt.figure(figsize=(12, 4))
            plt.title(f"Sample {shown}")

            plt.plot(signal, label="ECG")

            # overlay mask
            plt.plot(m * np.max(signal), alpha=0.5, label="Mask")

            plt.legend()
            plt.show()

            shown += 1


# =====================================================
# MAIN
# =====================================================

def main():

    print("Building loader...")
    loader = build_loader("train")

    # -------- CLASS IMBALANCE --------
    compute_class_distribution(loader)

    # -------- LABEL QUALITY --------
    analyze_qrs_segments(loader)

    # -------- VISUAL CHECK --------
    visualize_samples(loader)


if __name__ == "__main__":
    main()