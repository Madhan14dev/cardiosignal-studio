# import os
# os.environ['TORCHAUDIO_USE_BACKEND'] = 'SOUNDFILE'

# import json
# import torch
# import torchaudio
# from torch.utils.data import Dataset
# from config import SAMPLE_RATE, window_sec


# class MurmurDataset(Dataset):
#     def __init__(self, audio_dir, meta,
#                  sr=SAMPLE_RATE,
#                  window_sec=window_sec,
#                  max_windows=2,  
#                  normalize=True):

#         if isinstance(meta, str):
#             with open(meta, "r") as f:
#                 meta = json.load(f)

#         self.meta = meta
#         self.audio_dir = audio_dir
#         self.files = list(self.meta.keys())

#         self.sr = sr
#         self.window_sec = window_sec
#         self.window_size = int(window_sec * sr)
#         self.max_windows = max_windows  
#         self.normalize = normalize

#         self.samples = [(fname, self.meta[fname]["label"]) for fname in self.files]

#     def __len__(self):
#         return len(self.samples)

#     def __getitem__(self, idx):
#         fname, label = self.samples[idx]
#         path = os.path.join(self.audio_dir, fname)

#         wav, sr = torchaudio.load(path)
#         wav = wav.mean(0)

#         if self.normalize:
#             rms = torch.sqrt(torch.mean(wav ** 2) + 1e-8)
#             if rms > 0:
#                 wav = wav / rms

#         L = wav.shape[0]
#         L_sec = L / self.sr

#         if L_sec < 5:
#             num_windows = 1
#         # elif L_sec < 10:
#         #     num_windows = 2
#         else:
#             num_windows = 2

#         segments = []

#         for _ in range(num_windows):

#             if L < self.window_size:
#                 pad = self.window_size - L
#                 seg = torch.nn.functional.pad(wav, (0, pad))
#             else:
#                 start = torch.randint(0, L - self.window_size + 1, (1,)).item()
#                 seg = wav[start:start + self.window_size]

#             segments.append(seg)

#         if len(segments) < self.max_windows:
#             for _ in range(self.max_windows - len(segments)):
#                 segments.append(torch.zeros_like(segments[0]))

#         # segments = torch.cat(segments, dim=0)
#         segments = torch.stack(segments, dim=0)   

#         return segments, torch.tensor(label, dtype=torch.long)

import os
import torch
import torchaudio
from torch.utils.data import Dataset

class MurmurDataset(Dataset):
    """
    Advanced PCG Dataset for Phase 2 Supervised Classification.
    Ensures all samples are strictly (1, 30000) for QuartzNet.
    """
    def __init__(self, audio_dir, meta, target_sr=2000, target_len_sec=15, normalize=True):
        self.meta = meta
        self.audio_dir = audio_dir
        self.files = list(self.meta.keys())
        self.normalize = normalize
        self.target_sr = target_sr
        self.target_len = int(target_sr * target_len_sec) # 30,000 samples

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        label = self.meta[fname]["label"]
        path = os.path.join(self.audio_dir, fname)

        try:
            # 1. Load and Resample if necessary
            wav, sr = torchaudio.load(path)
            if sr != self.target_sr:
                wav = torchaudio.transforms.Resample(sr, self.target_sr)(wav)
            
            # 2. Convert to Mono and maintain (1, T) shape
            wav = wav.mean(0, keepdim=True)

            # 3. Standardization (RMS)
            if self.normalize:
                rms = torch.sqrt(torch.mean(wav ** 2) + 1e-8)
                wav = wav / (rms + 1e-8)

            # 4. Critical Shape Enforcement
            curr_len = wav.shape[-1]
            if curr_len < self.target_len:
                # Pad short signals with zeros (or repeat pad)
                pad_len = self.target_len - curr_len
                wav = torch.nn.functional.pad(wav, (0, pad_len))
            elif curr_len > self.target_len:
                # Crop long signals
                wav = wav[:, :self.target_len]

            return wav, torch.tensor(label, dtype=torch.long)

        except Exception as e:
            # Robustness: Return a zero tensor if file is corrupt
            return torch.zeros((1, self.target_len)), torch.tensor(label, dtype=torch.long)