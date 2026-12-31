# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np

# class GPUPCGAugment(nn.Module):
#     """
#     Fixed GPU Augmentation for PCG SSL.
#     Refactored to prevent 'Identity Washout' and ensure normalization consistency.
#     """
#     def __init__(self, target_len=30000, sr=2000):
#         super().__init__()
#         self.target_len = target_len
#         self.sr = sr

#     @torch.no_grad()
#     def invert_and_gain(self, x, prob=0.5):
#         """Random polarity inversion and gain adjustment."""
#         if torch.rand(1) > prob:
#             return x
        
#         # Polarity Inversion (Heart sounds are pressure waves, inversion is valid)
#         if torch.rand(1) > 0.5:
#             x = -x
            
#         # Gain adjustment (0.8x to 1.2x)
#         gain = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.8, 1.2)
#         return x * gain

#     @torch.no_grad()
#     def time_shift(self, x, prob=0.7):
#         """Cyclic shift to simulate different start points in the cardiac cycle."""
#         if torch.rand(1) > prob:
#             return x
#         shift = torch.randint(0, self.target_len // 4, (1,)).item()
#         return torch.roll(x, shifts=shift, dims=-1)

#     @torch.no_grad()
#     def add_baseline_wander(self, x, prob=0.3):
#         """Simulates low-freq breathing artifacts."""
#         if torch.rand(1) > prob:
#             return x
#         B, C, T = x.shape
#         t = torch.linspace(0, T/self.sr, T, device=x.device)
        
#         freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.1, 0.5)
#         phase = torch.empty(B, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
#         amp = torch.empty(B, 1, 1, device=x.device).uniform_(0.01, 0.05)
        
#         wander = amp * torch.sin(2 * np.pi * freq * t + phase)
#         return x + wander

#     @torch.no_grad()
#     def adaptive_time_mask(self, x, prob=0.4):
#         """Fixed: Constrained masking to prevent total signal loss."""
#         if torch.rand(1) > prob:
#             return x
#         B, C, T = x.shape
#         # Limit mask size to max 10% of signal per segment
#         mask_len = int(T * 0.1)
        
#         for _ in range(2): # Max 2 masks
#             start = torch.randint(0, T - mask_len, (1,)).item()
#             x[:, :, start:start+mask_len] = 0
#         return x

#     @torch.no_grad()
#     def bandpass_filter(self, x, prob=0.5):
#         """Stochastic frequency filtering to simulate different stethoscope responses."""
#         if torch.rand(1) > prob:
#             return x
        
#         B, C, T = x.shape
#         X = torch.fft.rfft(x, dim=-1)
#         freqs = torch.fft.rfftfreq(T, d=1.0 / self.sr).to(x.device)

#         # Heart sounds are mainly 20Hz-600Hz. We vary the cutoffs slightly.
#         low_cut = torch.randint(15, 40, (B,), device=x.device)
#         high_cut = torch.randint(400, 800, (B,), device=x.device)

#         mask = (freqs >= low_cut.view(-1, 1)) & (freqs <= high_cut.view(-1, 1))
#         X = X * mask.unsqueeze(1).float()
        
#         return torch.fft.irfft(X, n=T, dim=-1)

#     def normalize(self, x):
#         """Z-score normalization for encoder stability."""
#         eps = 1e-8
#         mean = x.mean(dim=-1, keepdim=True)
#         std = x.std(dim=-1, keepdim=True)
#         return (x - mean) / (std + eps)

#     def forward(self, x):
#         """
#         Input: (B, 1, 30000)
#         Applies a sequence of augmentations and returns a single 'view'.
#         """
#         # Sequential application with individual probabilities
#         x = self.invert_and_gain(x)
#         x = self.time_shift(x)
#         x = self.add_baseline_wander(x)
#         x = self.bandpass_filter(x)
#         x = self.adaptive_time_mask(x)
        
#         # Final Step: Standardize signal for the QuartzNet backbone
#         x = self.normalize(x)
        
#         return x

# # if __name__ == "__main__":
# #     augmenter = GPUPCGAugment()
# #     dummy_wav = torch.randn(4, 1, 30000).cuda()
# #     view = augmenter(dummy_wav)
# #     print(f"Augmented View Mean: {view.mean().item():.4f}, Std: {view.std().item():.4f}")
# #     assert view.shape == (4, 1, 30000)

import torch
import torch.nn as nn
import numpy as np


class GPUPCGAugment(nn.Module):
    """
    Strong GPU Augmentation for PCG SSL (SimCLR-ready)

    Key goals:
    - Force temporal invariance (time warp)
    - Simulate real-world noise conditions
    - Avoid identity mapping
    - Preserve cardiac semantics
    """

    def __init__(self, target_len=30000, sr=2000):
        super().__init__()
        self.target_len = target_len
        self.sr = sr

    # --------------------------------------------------
    # 1. Polarity + Gain
    # --------------------------------------------------
    @torch.no_grad()
    def invert_and_gain(self, x, prob=0.6):
        if torch.rand(1) > prob:
            return x

        if torch.rand(1) > 0.5:
            x = -x

        gain = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.7, 1.3)
        return x * gain

    # --------------------------------------------------
    # 2. Time Shift (cyclic)
    # --------------------------------------------------
    @torch.no_grad()
    def time_shift(self, x, prob=0.7):
        if torch.rand(1) > prob:
            return x

        shift = torch.randint(0, self.target_len // 3, (1,)).item()
        return torch.roll(x, shifts=shift, dims=-1)

    # --------------------------------------------------
    # 3. Time Stretch / Compression (CRITICAL)
    # --------------------------------------------------
    @torch.no_grad()
    def time_warp(self, x, prob=0.6):
        if torch.rand(1) > prob:
            return x

        B, C, T = x.shape
        scale = torch.empty(1).uniform_(0.8, 1.2).item()

        new_T = int(T * scale)

        x_resampled = torch.nn.functional.interpolate(
            x, size=new_T, mode="linear", align_corners=False
        )

        # Crop or pad back to target_len
        if new_T > T:
            start = torch.randint(0, new_T - T, (1,)).item()
            x_resampled = x_resampled[:, :, start:start+T]
        else:
            pad = T - new_T
            x_resampled = torch.nn.functional.pad(x_resampled, (0, pad))

        return x_resampled

    # --------------------------------------------------
    # 4. Gaussian Noise (Sensor noise)
    # --------------------------------------------------
    @torch.no_grad()
    def add_noise(self, x, prob=0.6):
        if torch.rand(1) > prob:
            return x

        noise_std = torch.empty(1).uniform_(0.005, 0.03).item()
        noise = torch.randn_like(x) * noise_std
        return x + noise

    # --------------------------------------------------
    # 5. Colored Noise (Low freq drift + high freq hiss)
    # --------------------------------------------------
    @torch.no_grad()
    def colored_noise(self, x, prob=0.4):
        if torch.rand(1) > prob:
            return x

        B, C, T = x.shape
        t = torch.linspace(0, T/self.sr, T, device=x.device)

        # Low frequency drift
        freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.1, 0.4)
        drift = 0.02 * torch.sin(2 * np.pi * freq * t)

        # High frequency hiss
        hiss = torch.randn_like(x) * 0.005

        return x + drift + hiss

    # --------------------------------------------------
    # 6. Frequency Masking (stronger)
    # --------------------------------------------------
    @torch.no_grad()
    def freq_mask(self, x, prob=0.5):
        if torch.rand(1) > prob:
            return x

        B, C, T = x.shape
        X = torch.fft.rfft(x, dim=-1)
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sr).to(x.device)

        low = torch.randint(20, 80, (B,), device=x.device)
        high = torch.randint(300, 900, (B,), device=x.device)

        mask = (freqs >= low.view(-1, 1)) & (freqs <= high.view(-1, 1))
        X = X * mask.unsqueeze(1)

        return torch.fft.irfft(X, n=T, dim=-1)

    # --------------------------------------------------
    # 7. Random Segment Dropout (VERY IMPORTANT)
    # --------------------------------------------------
    @torch.no_grad()
    def segment_dropout(self, x, prob=0.5):
        if torch.rand(1) > prob:
            return x

        B, C, T = x.shape
        seg_len = int(T * 0.08)

        for _ in range(2):
            start = torch.randint(0, T - seg_len, (1,)).item()
            x[:, :, start:start+seg_len] = 0

        return x

    # --------------------------------------------------
    # 8. Normalization
    # --------------------------------------------------
    def normalize(self, x):
        eps = 1e-8
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True)
        return (x - mean) / (std + eps)

    # --------------------------------------------------
    # FORWARD PIPELINE
    # --------------------------------------------------
    def forward(self, x):
        """
        Input: (B, 1, 30000)
        """

        # ---- Stage 1: Core transforms ----
        x = self.invert_and_gain(x)
        x = self.time_shift(x)

        # ---- Stage 2: Temporal difficulty ----
        x = self.time_warp(x)

        # ---- Stage 3: Noise realism ----
        x = self.add_noise(x)
        x = self.colored_noise(x)

        # ---- Stage 4: Frequency + structure ----
        x = self.freq_mask(x)
        x = self.segment_dropout(x)

        # ---- Final normalization ----
        x = self.normalize(x)

        return x