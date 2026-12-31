import os
import torchaudio
import numpy as np
from pathlib import Path
from collections import defaultdict

# ---------------------------------------------------
# PATH
# ---------------------------------------------------
AUDIO_DIR = r"/home/hariramanan/Project/madhan/hs_model_dir_v3/hs_model_dir/dataset/HS_DS"

# ---------------------------------------------------
# COLLECT ALL WAV FILES (RECURSIVE)
# ---------------------------------------------------
audio_path = Path(AUDIO_DIR)
wav_files = list(audio_path.glob("**/*.wav"))

print(f"Total WAV files found: {len(wav_files)}")

# ---------------------------------------------------
# COMPUTE DURATIONS
# ---------------------------------------------------
durations = []
failed_files = []
durations_by_dataset = defaultdict(list)

for wav_file in wav_files:
    path = str(wav_file)
    fname = wav_file.name

    try:
        wav, sr = torchaudio.load(path)
        duration = wav.shape[1] / sr  # seconds
        durations.append(duration)

        # dataset-wise grouping: first folder under AUDIO_DIR
        try:
            relative = wav_file.relative_to(audio_path)
            dataset_name = relative.parts[0] if len(relative.parts) > 1 else "root"
        except ValueError:
            dataset_name = "unknown"

        durations_by_dataset[dataset_name].append(duration)

    except Exception as e:
        print(f"Error loading {fname}: {e}")
        failed_files.append(fname)

if len(durations) == 0:
    print("No valid audio durations to compute.")
    exit(0)

Durations_arr = np.array(durations)

# ---------------------------------------------------
# OVERALL STATS
# ---------------------------------------------------
print("\n📊 Overall Duration Statistics (seconds)")
print("--------------------------------")
print(f"Total files: {len(durations)}")
print(f"Min:    {Durations_arr.min():.2f}")
print(f"Max:    {Durations_arr.max():.2f}")
print(f"Mean:   {Durations_arr.mean():.2f}")
print(f"Median: {np.median(Durations_arr):.2f}")
print(f"Std:    {Durations_arr.std():.2f}")

if len(failed_files) > 0:
    print(f"\n⚠️ Failed to load {len(failed_files)} files")

# ---------------------------------------------------
# DATASET-WISE STATS
# ---------------------------------------------------
print("\n📊 Dataset-wise Duration Statistics (seconds)")
print("------------------------------------------------")
for dataset_name, values in sorted(durations_by_dataset.items()):
    data_arr = np.array(values)
    print(f"\nDataset: {dataset_name} (files: {len(data_arr)})")
    print(f"  Min:    {data_arr.min():.2f}")
    print(f"  Max:    {data_arr.max():.2f}")
    print(f"  Mean:   {data_arr.mean():.2f}")
    print(f"  Median: {np.median(data_arr):.2f}")
    print(f"  Std:    {data_arr.std():.2f}")

# ---------------------------------------------------
# SECONDS RANGE-WISE FILE COUNT (OVERALL)
# ---------------------------------------------------
range_width = 5
max_duration = Durations_arr.max()
upper = int(np.ceil(max_duration / range_width)) * range_width
bins = np.arange(0, upper + range_width, range_width)
counts, edges = np.histogram(Durations_arr, bins=bins)

print("\n📉 Overall Duration distribution by range (seconds)")
print("------------------------------------------")
for i in range(len(counts)):
    left = edges[i]
    right = edges[i + 1]
    print(f"{left:.0f}-{right:.0f}s: {counts[i]}")

# ---------------------------------------------------
# OPTIONAL: HISTOGRAM
# ---------------------------------------------------
import matplotlib.pyplot as plt

plt.hist(Durations_arr, bins=50)
plt.title("HS_DS Audio Duration Distribution")
plt.xlabel("Duration (seconds)")
plt.ylabel("Count")
plt.show()