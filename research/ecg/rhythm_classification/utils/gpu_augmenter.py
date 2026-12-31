import torch
import torch.nn as nn
import numpy as np

class GPUAugmenter(nn.Module):
    """
    Advanced GPU-accelerated augmentations for 1D Medical Signals (ECG/Audio).
    Optimized for Barlow Twins and SimCLR pretraining.
    """
    def __init__(self, prob=0.5, sample_rate=250):
        super().__init__()
        self.prob = prob
        self.sample_rate = sample_rate # Standard for ECG, adjust for Audio

    def forward(self, x):
        # x shape: (Batch, 1, Time)
        
        # 1. Baseline Wander (Medical Specific)
        # Simulates low-frequency noise from breathing or electrode movement
        if torch.rand(1).item() < self.prob:
            x = self.add_baseline_wander(x)

        # 2. Adaptive Gaussian Noise
        if torch.rand(1).item() < self.prob:
            # Noise level relative to the signal amplitude
            std = 0.02 * torch.std(x, dim=-1, keepdim=True)
            x = x + torch.randn_like(x) * std

        # 3. Dynamic Scaling
        if torch.rand(1).item() < self.prob:
            scale = torch.empty(x.size(0), 1, 1, device=x.device).uniform_(0.7, 1.3)
            x = x * scale

        # 4. Random Circular Shift
        if torch.rand(1).item() < self.prob:
            shift = torch.randint(-100, 100, (1,)).item()
            x = torch.roll(x, shifts=shift, dims=-1)

        # 5. Frequency Masking (Signal "Dropout")
        # Zeros out random segments to force the model to learn temporal context
        if torch.rand(1).item() < self.prob:
            x = self.apply_masking(x)

        # 6. Signal Inversion (Lead Swap Simulation)
        if torch.rand(1).item() < 0.2: # Lower probability for inversion
            x = x * -1.0

        return x

    def add_baseline_wander(self, x):
        """Adds a low-frequency sine wave to simulate baseline drift."""
        batch, _, length = x.shape
        t = torch.linspace(0, length / self.sample_rate, length, device=x.device)
        
        # Random frequency between 0.1Hz and 0.5Hz (Typical breathing rate)
        freq = torch.empty(batch, 1, 1, device=x.device).uniform_(0.1, 0.5)
        # Random phase and amplitude
        phase = torch.empty(batch, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
        amp = torch.empty(batch, 1, 1, device=x.device).uniform_(0.05, 0.15)
        
        wander = amp * torch.sin(2 * np.pi * freq * t + phase)
        return x + wander

    def apply_masking(self, x):
        """Randomly masks a chunk of the signal (Time Masking)."""
        batch, _, length = x.shape
        mask_len = int(length * 0.1) # Mask 10% of the signal
        
        for i in range(batch):
            start = torch.randint(0, length - mask_len, (1,)).item()
            x[i, :, start : start + mask_len] = 0
        return x