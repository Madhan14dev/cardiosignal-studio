import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from utils.gpu_augment import augmentor
import json
# =====================================================
# CONFIG
# =====================================================

SAMPLE_RATE = 2000
DURATION = 15
TARGET_LEN = SAMPLE_RATE * DURATION
N_MELS = 64
HOP_LENGTH = 256
N_FFT = 512

MIXUP_PROB = 0.3
MIXUP_ALPHA = 0.4

# =====================================================
# UTILS
# =====================================================

def reflect_pad(y, target_len):
    if len(y) >= target_len:
        return y
    return np.pad(y, (0, target_len - len(y)), mode='reflect')

def random_crop(y):
    if len(y) <= TARGET_LEN:
        return reflect_pad(y, TARGET_LEN)
    start = np.random.randint(0, len(y) - TARGET_LEN)
    return y[start:start + TARGET_LEN]

def center_crop(y):
    if len(y) <= TARGET_LEN:
        return reflect_pad(y, TARGET_LEN)
    start = (len(y) - TARGET_LEN) // 2
    return y[start:start + TARGET_LEN]

def compute_logmel(y):
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
        hop_length=HOP_LENGTH,    
        n_fft=N_FFT         
    )

    mel = librosa.power_to_db(mel)

    # ---------------- FORCE FIXED TIME DIM ----------------
    target_frames = 120  # 15s at 2000Hz with hop_length=256 -> ~117 frames, so 120 is a safe fixed size

    if mel.shape[1] < target_frames:
        pad_width = target_frames - mel.shape[1]
        mel = np.pad(mel, ((0, 0), (0, pad_width)), mode='constant')
    else:
        mel = mel[:, :target_frames]

    return mel
# =====================================================
# DATASET
# =====================================================

class PCGDataset(Dataset):

    def __init__(self, meta_path, split):
        with open(meta_path, "r") as f:
            meta = json.load(f)

        self.items = [v for v in meta.values() if v["split"] == split]
        self.split = split

    def __len__(self):
        return len(self.items)

    # -------------------------------------------------
    # MIXUP (on spectrogram)
    # -------------------------------------------------

    def apply_mixup(self, mel1, label1):
        if np.random.rand() > MIXUP_PROB:
            return mel1, label1

        idx2 = np.random.randint(0, len(self.items))
        item2 = self.items[idx2]

        y2, _ = librosa.load(item2["path"], sr=SAMPLE_RATE)
        y2 = (y2 - np.mean(y2)) / (np.std(y2) + 1e-6)
        y2 = random_crop(y2)

        mel2 = compute_logmel(y2)

        lam = np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA)

        mel = lam * mel1 + (1 - lam) * mel2
        label = (label1, item2["label"], lam)

        return mel, label

    def __getitem__(self, idx):
        item = self.items[idx]
        path = item["path"]
        label = item["label"]

        # ---------------- LOAD ----------------
        y, _ = librosa.load(path, sr=SAMPLE_RATE)
        y = (y - np.mean(y)) / (np.std(y) + 1e-6)

        # ---------------- CROP ----------------
        if self.split == "train":
            y = random_crop(y)
            y = augmentor.apply_audio(y)
        else:
            y = reflect_pad(y, TARGET_LEN)

        # ---------------- MEL ----------------
        mel = compute_logmel(y)

        # if self.split == "train":
        #     # REDUCE MASKING IMPACT
        #     mel = augmentor.apply_spec(mel)


        mel = torch.tensor(mel, dtype=torch.float32).unsqueeze(0)

        # Handle mixup labels
        if isinstance(label, tuple):
            y1, y2, lam = label
            return mel, (torch.tensor(y1), torch.tensor(y2), lam)

        return mel, torch.tensor(label)