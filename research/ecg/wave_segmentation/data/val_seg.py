#!/usr/bin/env python3

from pathlib import Path
import webdataset as wds
import numpy as np
import io

TAR_PATH = str(Path(__file__).resolve().parents[1] / "dataset/ecg_segmentation_dataset_110/train-000111.tar")

LABELS = {
    0: "BG",
    1: "P",
    2: "QRS",
    3: "T"
}


def inspect_dataset():

    def decode_sample(sample):
        sample["ecg.npy"] = np.load(io.BytesIO(sample["ecg.npy"]))
        sample["mask.npy"] = np.load(io.BytesIO(sample["mask.npy"]))
        return sample

    dataset = (
        wds.WebDataset(TAR_PATH, shardshuffle=False)
        .map(decode_sample)
    )

    ludb_count = 0

    for sample in dataset:

        key = sample.get("__key__", "")
        if "ludb" not in key:
            continue

        print("\n" + "=" * 80)
        print(f"Sample: {key}")

        # --- Safe extraction ---
        try:
            ecg = sample["ecg.npy"]
            mask = sample["mask.npy"]
        except KeyError as e:
            print(f"Missing required field: {e}")
            continue

        meta = sample.get("meta.json", {})

        # --- Shape validation ---
        if ecg.shape != mask.shape:
            print(f"⚠ Shape mismatch: ECG {ecg.shape} vs Mask {mask.shape}")
            continue

        print(f"ECG shape: {ecg.shape}, Mask shape: {mask.shape}")
        print(
            f"ECG stats: "
            f"mean={np.mean(ecg):.4f}, "
            f"std={np.std(ecg):.4f}, "
            f"min={np.min(ecg):.4f}, "
            f"max={np.max(ecg):.4f}"
        )

        # --- Label distribution ---
        unique, counts = np.unique(mask, return_counts=True)

        print("\nMask label distribution:")
        for label, count in zip(unique, counts):
            pct = 100 * count / len(mask)
            print(f"  {LABELS.get(label, '?')}: {count:5d} ({pct:5.1f}%)")

        # --- Region extraction ---
        print("\nRegions in first 1500 samples:")
        window = mask[:1500]

        i = 0
        region_num = 1

        while i < len(window):

            if window[i] == 0:
                i += 1
                continue

            label = window[i]
            start = i

            while i < len(window) and window[i] == label:
                i += 1

            end = i - 1
            length = i - start

            print(
                f"  Region {region_num}: "
                f"{LABELS.get(label, '?'):4s} "
                f"{start:4d}-{end:4d} (len={length})"
            )

            region_num += 1

        ludb_count += 1
        if ludb_count >= 3:
            break

    print("\n" + "=" * 80)
    print(f"Total samples inspected: {ludb_count}")


if __name__ == "__main__":
    inspect_dataset()
