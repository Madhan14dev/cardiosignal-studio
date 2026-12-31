# ============================================================
# FIXED AUGMENTATION PIPELINE (PRODUCTION-STABLE)
# - CPU: Weak audio augmentation (NumPy)
# - GPU: Controlled spectrogram augmentation (Torch)
# - No over-augmentation
# - No pipeline violations
# ============================================================

# ============================================================
# CPU AUDIO AUGMENTATION (WEAK + SAFE)
# ============================================================

import numpy as np
import random


class AudioAugmentations:
    def __init__(
        self,
        noise_std_range=(0.001, 0.003),
        shift_ratio=0.02,
        apply_prob=0.3,
        seed=None
    ):
        self.noise_std_range = noise_std_range
        self.shift_ratio = shift_ratio
        self.apply_prob = apply_prob

        if seed is not None:
            np.random.seed(seed)
            random.seed(seed)

    def add_noise(self, y):
        std = np.random.uniform(*self.noise_std_range)
        noise = np.random.randn(len(y)) * std
        return y + noise

    def time_shift(self, y):
        max_shift = int(self.shift_ratio * len(y))
        if max_shift <= 0:
            return y
        shift = np.random.randint(0, max_shift)
        return np.roll(y, shift)

    def apply_audio(self, y):
        # apply ONLY one augmentation max
        if random.random() < self.apply_prob:
            if random.random() < 0.5:
                y = self.add_noise(y)
            else:
                y = self.time_shift(y)
        return y


augmentor = AudioAugmentations()


# ============================================================
# GPU SPEC AUGMENTATION (CONTROLLED + STOCHASTIC)
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class AugConfig:
    freq_mask_ratio = 0.1
    time_mask_ratio = 0.05
    apply_prob = 0.5

    low_freq_ratio = 0.05
    high_freq_ratio = 0.9

    stretch_min = 0.95
    stretch_max = 1.05

    min_ops = 1
    max_ops = 2


class GPUSpecAugment(nn.Module):
    def __init__(self, config=AugConfig()):
        super().__init__()
        self.config = config

    # --------------------------------------------------------
    # FREQ MASK
    # --------------------------------------------------------
    def freq_mask(self, x):
        B, C, Freq, Time = x.shape
        mask_size = int(Freq * self.config.freq_mask_ratio)

        if mask_size <= 0:
            return x

        for i in range(B):
            if random.random() < self.config.apply_prob:
                f0 = random.randint(0, Freq - mask_size)
                x[i, :, f0:f0 + mask_size, :] = 0
        return x

    # --------------------------------------------------------
    # TIME MASK
    # --------------------------------------------------------
    def time_mask(self, x):
        B, C, Freq, Time = x.shape
        mask_size = int(Time * self.config.time_mask_ratio)

        if mask_size <= 0:
            return x

        for i in range(B):
            if random.random() < self.config.apply_prob:
                t0 = random.randint(0, Time - mask_size)
                x[i, :, :, t0:t0 + mask_size] = 0
        return x

    # --------------------------------------------------------
    # BAND PASS
    # --------------------------------------------------------
    def band_pass(self, x):
        B, C, Freq, Time = x.shape

        low = int(Freq * self.config.low_freq_ratio)
        high = int(Freq * self.config.high_freq_ratio)

        if low >= high:
            return x

        for i in range(B):
            if random.random() < self.config.apply_prob:
                mask = torch.ones_like(x[i])
                mask[:, :low, :] = 0
                mask[:, high:, :] = 0
                x[i] = x[i] * mask
        return x

    # --------------------------------------------------------
    # TIME STRETCH
    # --------------------------------------------------------
    def time_stretch(self, x):
        B, C, Freq, Time = x.shape

        if random.random() > self.config.apply_prob:
            return x

        stretch = random.uniform(
            self.config.stretch_min,
            self.config.stretch_max
        )

        new_time = int(Time * stretch)

        x = F.interpolate(
            x,
            size=(Freq, new_time),
            mode="bilinear",
            align_corners=False
        )

        if new_time > Time:
            x = x[:, :, :, :Time]
        else:
            pad = Time - new_time
            x = F.pad(x, (0, pad))

        return x

    # --------------------------------------------------------
    # FORWARD (KEY FIX: STOCHASTIC SELECTION)
    # --------------------------------------------------------
    def forward(self, x):
        x = x.clone()

        ops = [
            self.freq_mask,
            self.time_mask,
            self.band_pass,
            self.time_stretch
        ]

        num_ops = random.randint(self.config.min_ops, self.config.max_ops)
        selected_ops = random.sample(ops, num_ops)

        for op in selected_ops:
            x = op(x)

        return x


# ============================================================
# USAGE NOTE (IMPORTANT)
# ============================================================
"""
Dataset (CPU):
    use -> augmentor.apply_audio()

Training Loop (GPU):
    gpu_aug = GPUSpecAugment().to(device)
    x = gpu_aug(x)

DO NOT mix both in dataset
"""