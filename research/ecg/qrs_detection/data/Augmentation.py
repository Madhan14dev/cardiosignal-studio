# # =====================================================
# # GPU ECG SSL AUGMENTATION (PRODUCTION-GRADE)
# # =====================================================

# import torch
# import torch.nn.functional as F
# import math
# import logging

# logger = logging.getLogger(__name__)


# class GPUAugmentation:
#     def __init__(
#         self,
#         noise_std=0.002,
#         shift_max=0.1,
#         scale_min=0.85,
#         scale_max=1.15,
#         stretch_min=0.95,
#         stretch_max=1.05,
#         wander_prob=0.3,
#         powerline_prob=0.3,
#         freq_mask_prob=0.3
#     ):
#         self.noise_std = noise_std
#         self.shift_max = shift_max
#         self.scale_min = scale_min
#         self.scale_max = scale_max
#         self.stretch_min = stretch_min
#         self.stretch_max = stretch_max
#         self.wander_prob = wander_prob
#         self.powerline_prob = powerline_prob
#         self.freq_mask_prob = freq_mask_prob

#     # =====================================================
#     # MAIN API
#     # =====================================================

#     def __call__(self, x: torch.Tensor):
#         """
#         x: (B, 1, T)
#         Returns:
#             x1, x2: two augmented views
#         """
#         if not isinstance(x, torch.Tensor):
#             raise TypeError("Input must be torch.Tensor")

#         if x.ndim != 3:
#             raise ValueError(f"Expected input shape (B, 1, T), got {x.shape}")

#         x1 = self.apply(x.clone())
#         x2 = self.apply(x.clone())

#         return x1, x2

#     # =====================================================
#     # AUGMENTATION PIPELINE (FIXED)
#     # =====================================================

#     def apply(self, x: torch.Tensor):
#         """
#         Always apply base augmentations.
#         Controlled stochasticity inside each transform.
#         """

#         try:
#             # --- Core augmentations (always applied probabilistically) ---
#             x = self.random_shift(x, prob=0.8)
#             x = self.amplitude_scale(x, prob=0.8)
#             x = self.add_noise(x, prob=0.6)

#             # --- Time stretch (optional global op) ---
#             if torch.rand(1, device=x.device) < 0.5:
#                 x = self.time_stretch(x)

#             # --- Physiological noise ---
#             x = self.add_baseline_wander(x, prob=self.wander_prob)
#             x = self.add_powerline_noise(x, prob=self.powerline_prob)
#             x = self.frequency_mask(x, prob=self.freq_mask_prob)

#             # --- Normalization ---
#             x = (x - x.mean(dim=-1, keepdim=True)) / (
#                 x.std(dim=-1, keepdim=True) + 1e-6
#             )

#             x = torch.clamp(x, -5.0, 5.0)

#             # --- Safety check ---
#             if not torch.isfinite(x).all():
#                 raise RuntimeError("Invalid values after augmentation")

#             return x

#         except Exception as e:
#             logger.error(f"Augmentation failure: {str(e)}")
#             raise

#     # =====================================================
#     # AUGMENTATION OPS
#     # =====================================================

#     def add_noise(self, x, prob):
#         B = x.shape[0]
#         noise = torch.randn_like(x) * self.noise_std
#         mask = (torch.rand(B, 1, 1, device=x.device) < prob)
#         return torch.where(mask, x + noise, x)

#     def random_shift(self, x, prob):
#         B, C, T = x.shape

#         mask = (torch.rand(B, device=x.device) < prob)

#         shifts = (torch.rand(B, device=x.device) * T * self.shift_max).int()
#         directions = torch.where(
#             torch.rand(B, device=x.device) < 0.5,
#             torch.ones(B, device=x.device, dtype=torch.int32),
#             -torch.ones(B, device=x.device, dtype=torch.int32)
#         )
#         shifts = shifts * directions

#         idx = torch.where(mask)[0]

#         # Controlled loop only on active samples
#         for i in idx:
#             x[i] = torch.roll(x[i], shifts=int(shifts[i].item()), dims=-1)

#         return x

#     def amplitude_scale(self, x, prob):
#         B = x.shape[0]
#         scales = torch.empty(B, 1, 1, device=x.device).uniform_(
#             self.scale_min, self.scale_max
#         )
#         mask = (torch.rand(B, 1, 1, device=x.device) < prob)
#         return torch.where(mask, x * scales, x)

#     def time_stretch(self, x):
#         B, C, T = x.shape

#         stretch_factor = torch.empty(1, device=x.device).uniform_(
#             self.stretch_min, self.stretch_max
#         ).item()

#         new_len = max(1, int(T * stretch_factor))

#         stretched = F.interpolate(
#             x, size=new_len, mode="linear", align_corners=False
#         )

#         restored = F.interpolate(
#             stretched, size=T, mode="linear", align_corners=False
#         )

#         return restored

#     def add_baseline_wander(self, x, prob):
#         B, C, T = x.shape

#         t = torch.linspace(0, 15, T, device=x.device).view(1, 1, T)

#         freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.15, 0.5)
#         amp = torch.empty(B, 1, 1, device=x.device).uniform_(0.1, 0.3)

#         wander = amp * torch.sin(2 * math.pi * freq * t)

#         mask = (torch.rand(B, 1, 1, device=x.device) < prob)

#         return torch.where(mask, x + wander, x)

#     def add_powerline_noise(self, x, prob):
#         B, C, T = x.shape

#         t = torch.linspace(0, 15, T, device=x.device).view(1, 1, T)

#         freq_choice = torch.randint(0, 2, (B, 1, 1), device=x.device)
#         freq = torch.where(freq_choice == 0, 50.0, 60.0)

#         amp = torch.empty(B, 1, 1, device=x.device).uniform_(0.01, 0.05)

#         noise = amp * torch.sin(2 * math.pi * freq * t)

#         mask = (torch.rand(B, 1, 1, device=x.device) < prob)

#         return torch.where(mask, x + noise, x)

#     def frequency_mask(self, x, prob, mask_ratio=0.1):
#         B, C, T = x.shape

#         xf = torch.fft.rfft(x, dim=-1)
#         seq_len = xf.shape[-1]

#         M = int(seq_len * mask_ratio)
#         if M <= 0:
#             return x

#         mask = (torch.rand(B, 1, 1, device=x.device) < prob)

#         starts = torch.randint(
#             0, max(1, seq_len - M), (B, 1, 1), device=x.device
#         )

#         idx = torch.arange(seq_len, device=x.device).view(1, 1, seq_len)
#         freq_mask = (idx >= starts) & (idx < (starts + M))

#         apply_mask = freq_mask & mask

#         xf = torch.where(apply_mask, xf * 0.1, xf)

#         x = torch.fft.irfft(xf, n=T, dim=-1)

#         return x

# =====================================================
# LIGHTWEIGHT + STABLE ECG SSL AUGMENTATION (FINAL)
# =====================================================

import torch
import torch.nn.functional as F
import math
import logging

logger = logging.getLogger(__name__)


class GPUAugmentation:
    """
    Final design:
    - Weak + Strong view (asymmetric)
    - Max 2 transforms per sample
    - Reduced intensity
    - Numerically stable
    """

    def __init__(
        self,
        noise_std=0.001,
        shift_max=0.05,
        scale_min=0.9,
        scale_max=1.1,
        stretch_min=0.95,
        stretch_max=1.05,
        wander_prob=0.2,
        powerline_prob=0.2,
        freq_mask_prob=0.2
    ):
        self.noise_std = noise_std
        self.shift_max = shift_max
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.stretch_min = stretch_min
        self.stretch_max = stretch_max
        self.wander_prob = wander_prob
        self.powerline_prob = powerline_prob
        self.freq_mask_prob = freq_mask_prob

    # =====================================================
    # MAIN API
    # =====================================================

    def __call__(self, x: torch.Tensor):
        if not isinstance(x, torch.Tensor):
            raise TypeError("Input must be torch.Tensor")

        if x.ndim != 3:
            raise ValueError(f"Expected (B,1,T), got {x.shape}")

        x1 = self.strong_apply(x.clone())
        x2 = self.weak_apply(x.clone())

        return x1, x2

    # =====================================================
    # WEAK VIEW (ANCHOR)
    # =====================================================

    def weak_apply(self, x):
        x = self.amplitude_scale(x, prob=0.5)
        x = self.add_noise(x, prob=0.3)

        return self.normalize(x)

    # =====================================================
    # STRONG VIEW (CONTROLLED)
    # =====================================================

    def strong_apply(self, x):
        ops = []

        if torch.rand(1, device=x.device) < 0.5:
            ops.append(lambda t: self.random_shift(t, prob=1.0))

        if torch.rand(1, device=x.device) < 0.5:
            ops.append(lambda t: self.amplitude_scale(t, prob=1.0))

        if torch.rand(1, device=x.device) < 0.5:
            ops.append(lambda t: self.add_noise(t, prob=1.0))

        if torch.rand(1, device=x.device) < 0.3:
            ops.append(lambda t: self.time_stretch(t))

        if torch.rand(1, device=x.device) < 0.2:
            ops.append(lambda t: self.frequency_mask(t, prob=1.0))

        # Apply at most 2 augmentations
        for op in ops[:2]:
            x = op(x)

        x = self.add_baseline_wander(x, prob=self.wander_prob)
        x = self.add_powerline_noise(x, prob=self.powerline_prob)

        return self.normalize(x)

    # =====================================================
    # NORMALIZATION
    # =====================================================

    def normalize(self, x):
        x = (x - x.mean(dim=-1, keepdim=True)) / (
            x.std(dim=-1, keepdim=True) + 1e-6
        )
        x = torch.clamp(x, -5.0, 5.0)

        if not torch.isfinite(x).all():
            raise RuntimeError("Invalid values after augmentation")

        return x

    # =====================================================
    # AUGMENTATION OPS
    # =====================================================

    def add_noise(self, x, prob):
        B = x.shape[0]
        noise = torch.randn_like(x) * self.noise_std
        mask = (torch.rand(B, 1, 1, device=x.device) < prob)
        return torch.where(mask, x + noise, x)

    def amplitude_scale(self, x, prob):
        B = x.shape[0]
        scales = torch.empty(B, 1, 1, device=x.device).uniform_(
            self.scale_min, self.scale_max
        )
        mask = (torch.rand(B, 1, 1, device=x.device) < prob)
        return torch.where(mask, x * scales, x)

    def random_shift(self, x, prob):
        B, _, T = x.shape

        mask = (torch.rand(B, device=x.device) < prob)

        shifts = (torch.rand(B, device=x.device) * T * self.shift_max).int()
        directions = torch.where(
            torch.rand(B, device=x.device) < 0.5,
            1, -1
        )
        shifts = shifts * directions

        idx = torch.where(mask)[0]

        for i in idx:
            x[i] = torch.roll(x[i], shifts=int(shifts[i].item()), dims=-1)

        return x

    def time_stretch(self, x):
        _, _, T = x.shape

        factor = torch.empty(1, device=x.device).uniform_(
            self.stretch_min, self.stretch_max
        ).item()

        new_len = max(1, int(T * factor))

        stretched = F.interpolate(x, size=new_len, mode="linear", align_corners=False)
        restored = F.interpolate(stretched, size=T, mode="linear", align_corners=False)

        return restored

    def add_baseline_wander(self, x, prob):
        B, _, T = x.shape

        t = torch.linspace(0, 15, T, device=x.device).view(1, 1, T)

        freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.15, 0.5)
        amp = torch.empty(B, 1, 1, device=x.device).uniform_(0.05, 0.2)

        wander = amp * torch.sin(2 * math.pi * freq * t)

        mask = (torch.rand(B, 1, 1, device=x.device) < prob)
        return torch.where(mask, x + wander, x)

    def add_powerline_noise(self, x, prob):
        B, _, T = x.shape

        t = torch.linspace(0, 15, T, device=x.device).view(1, 1, T)

        freq_choice = torch.randint(0, 2, (B, 1, 1), device=x.device)
        freq = torch.where(freq_choice == 0, 50.0, 60.0)

        amp = torch.empty(B, 1, 1, device=x.device).uniform_(0.005, 0.03)

        noise = amp * torch.sin(2 * math.pi * freq * t)

        mask = (torch.rand(B, 1, 1, device=x.device) < prob)
        return torch.where(mask, x + noise, x)

    def frequency_mask(self, x, prob, mask_ratio=0.1):
        B, _, T = x.shape

        xf = torch.fft.rfft(x, dim=-1)
        seq_len = xf.shape[-1]

        M = int(seq_len * mask_ratio)
        if M <= 0:
            return x

        mask = (torch.rand(B, 1, 1, device=x.device) < prob)

        starts = torch.randint(
            0, max(1, seq_len - M), (B, 1, 1), device=x.device
        )

        idx = torch.arange(seq_len, device=x.device).view(1, 1, seq_len)
        freq_mask = (idx >= starts) & (idx < (starts + M))

        apply_mask = freq_mask & mask

        xf = torch.where(apply_mask, xf * 0.1, xf)

        x = torch.fft.irfft(xf, n=T, dim=-1)

        return x