import json
import numpy as np
import librosa
import torch
from torch.utils.data import Dataset
from utils.gpu_augment import augmentor   # CPU augmentor

SAMPLE_RATE = 2000
DURATION = 15
TARGET_LEN = SAMPLE_RATE * DURATION
N_MELS = 64
HOP_LENGTH = 256
N_FFT = 512


def reflect_pad(y, target_len):
    if len(y) >= target_len:
        return y
    return np.pad(y, (0, target_len - len(y)), mode='reflect')


def random_crop(y):
    if len(y) <= TARGET_LEN:
        return reflect_pad(y, TARGET_LEN)
    start = np.random.randint(0, len(y) - TARGET_LEN)
    return y[start:start + TARGET_LEN]


class PCGSSLData(Dataset):
    def __init__(self, meta_path):
        with open(meta_path, "r") as f:
            meta = json.load(f)
        self.items = list(meta.values())

    def __len__(self):
        return len(self.items)

    def _to_logmel(self, y):
        mel = librosa.feature.melspectrogram(
            y=y,
            sr=SAMPLE_RATE,
            n_mels=N_MELS,
            hop_length=HOP_LENGTH,
            n_fft=N_FFT
        )
        mel = librosa.power_to_db(mel, top_db=80)
        return mel

    def __getitem__(self, idx):
        item = self.items[idx]
        path = item["path"]

        y, _ = librosa.load(path, sr=SAMPLE_RATE)
        y = (y - np.mean(y)) / (np.std(y) + 1e-6)

        base = random_crop(y)

        y1 = augmentor.apply_audio(base.copy())
        y2 = augmentor.apply_audio(base.copy())

        m1 = self._to_logmel(y1)
        m2 = self._to_logmel(y2)

        m1 = torch.tensor(m1, dtype=torch.float32).unsqueeze(0)
        m2 = torch.tensor(m2, dtype=torch.float32).unsqueeze(0)

        return m1, m2