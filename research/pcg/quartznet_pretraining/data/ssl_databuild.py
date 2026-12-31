import os
import torch
import torchaudio
import numpy as np
from torch.utils.data import Dataset

class SSLDataset(Dataset):
    """
    Advanced SSL Dataset optimized for PCG Barlow Twins Training.
    
    Key Features:
    - Fixed-window sampling (30,000 samples / 15 seconds).
    - Repeat padding for short signals to maintain rhythmic integrity.
    - RMS Normalization for amplitude consistency across stethoscopes.
    """

    def __init__(
        self,
        audio_dir,
        meta,
        sr=2000,
        window_sec=15,
        normalize=True
    ):
        self.audio_dir = audio_dir
        self.meta = meta
        self.files = list(self.meta.keys())

        self.sr = sr
        self.window_sec = window_sec
        self.target_length = int(window_sec * sr) # Default: 30,000
        self.normalize = normalize

    def __len__(self):
        return len(self.files)

    def repeat_pad(self, wav):
        """
        Cycles the heart sound to fill the window if the source is too short.
        Prevents artificial silence gaps that confuse 1D-CNNs.
        """
        n_repeats = int(np.ceil(self.target_length / wav.shape[-1]))
        wav = wav.repeat(1, n_repeats)
        return wav[:, :self.target_length]

    def __getitem__(self, idx):
        fname = self.files[idx]
        path = os.path.join(self.audio_dir, fname)

        try:
            # Load and ensure Mono
            wav, sr = torchaudio.load(path)
            if sr != self.sr:
                wav = torchaudio.transforms.Resample(sr, self.sr)(wav)
            
            wav = wav.mean(0, keepdim=True) # (1, T)

            # 1. Normalize Amplitude (RMS)
            # Critical for SSL stability across different recording gains
            if self.normalize:
                rms = torch.sqrt(torch.mean(wav**2) + 1e-8)
                wav = wav / (rms + 1e-8)

            # 2. Fix Length to 30,000 Samples
            current_len = wav.shape[-1]
            
            if current_len < self.target_length:
                # Use repeat padding for short clips
                wav = self.repeat_pad(wav)
            elif current_len > self.target_length:
                # Random crop for long clips to increase view diversity
                start = torch.randint(0, current_len - self.target_length + 1, (1,)).item()
                wav = wav[:, start : start + self.target_length]

            # Return (1, 30000) tensor. 
            # The Training Loop will apply two different augmentations to this.
            return wav

        except Exception as e:
            # Return a zero tensor if file is corrupt to prevent crashing the batch
            return torch.zeros((1, self.target_length))