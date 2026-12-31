import os
import torchaudio
import numpy as np
from data.dataset_loader import get_dataset_by_split
from config import AUDIO_DIR,SPLIT_JSON

# ---------------------------------------------------
# PATH
# ---------------------------------------------------

# ---------------------------------------------------
# LOAD TEST META
# ---------------------------------------------------
meta = get_dataset_by_split("train", SPLIT_JSON)

print(f"Total train files: {len(meta)}")

# ---------------------------------------------------
# COMPUTE DURATIONS
# ---------------------------------------------------
durations = []

for fname in meta.keys():

    path = os.path.join(AUDIO_DIR, fname)

    try:
        wav, sr = torchaudio.load(path)
        duration = wav.shape[1] / sr  # seconds
        durations.append(duration)

    except Exception as e:
        print(f"Error loading {fname}: {e}")

durations = np.array(durations)

# ---------------------------------------------------
# STATS
# ---------------------------------------------------
print("\n📊 Duration Statistics (seconds)")
print("--------------------------------")
print(f"Min:    {durations.min():.2f}")
print(f"Max:    {durations.max():.2f}")
print(f"Mean:   {durations.mean():.2f}")
print(f"Median: {np.median(durations):.2f}")

# ---------------------------------------------------
# SECONDS RANGE-WISE FILE COUNT
# ---------------------------------------------------
range_width = 5
max_duration = durations.max()
upper = int(np.ceil(max_duration / range_width)) * range_width
bins = np.arange(0, upper + range_width, range_width)
counts, edges = np.histogram(durations, bins=bins)

print("\n📉 Duration distribution by range (seconds)")
print("------------------------------------------")
for i in range(len(counts)):
    left = edges[i]
    right = edges[i + 1]
    print(f"{left:.0f}-{right:.0f}s: {counts[i]}")

# ---------------------------------------------------
# OPTIONAL: HISTOGRAM
# ---------------------------------------------------
import matplotlib.pyplot as plt

plt.hist(durations, bins=50)
plt.title("Test Set Audio Duration Distribution")
plt.xlabel("Duration (seconds)")
plt.ylabel("Count")
plt.show()