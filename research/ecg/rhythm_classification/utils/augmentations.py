import torch
import torch.nn as nn

class GPUAugmenter(nn.Module):
    def __init__(self, prob=0.5):
        super().__init__()
        self.prob = prob

    def forward(self, x):
        # x shape: (Batch, Channels, Length) -> (B, 1, 2500)
        B, C, L = x.shape
        device = x.device
        aug_x = x.clone()

        # 1. Random Gaussian Noise
        if torch.rand(1).item() < self.prob:
            noise = torch.randn_like(aug_x) * 0.05
            aug_x += noise

        # 2. Dynamic Baseline Wander (Random Freq, Phase, Amplitude)
        if torch.rand(1).item() < self.prob:
            t = torch.linspace(0, 1, steps=L, device=device).view(1, 1, L).expand(B, 1, L)
            freqs = torch.empty(B, 1, 1, device=device).uniform_(0.1, 0.5)
            phases = torch.empty(B, 1, 1, device=device).uniform_(0, 2 * torch.pi)
            amps = torch.empty(B, 1, 1, device=device).uniform_(0.05, 0.2)
            
            wander = amps * torch.sin(2 * torch.pi * freqs * t + phases)
            aug_x += wander

        # 3. Random Scale (Gain adjustment)
        if torch.rand(1).item() < self.prob:
            scale = torch.empty(B, 1, 1, device=device).uniform_(0.7, 1.3)
            aug_x *= scale

        # 4. Random Temporal Cutout / Masking (NEW)
        # Zeros out a continuous 0.5 second block (125 samples at 250Hz)
        if torch.rand(1).item() < self.prob:
            mask_len = 125 
            # Vectorized random start indices for each batch element
            starts = torch.randint(0, L - mask_len, (B, 1, 1), device=device)
            idx = torch.arange(L, device=device).view(1, 1, L)
            # Create boolean mask and apply zeros
            mask = (idx >= starts) & (idx < starts + mask_len)
            aug_x = aug_x.masked_fill(mask, 0.0)

        # 5. Random Temporal Shift / Roll (NEW)
        # Shifts signal left or right by up to 1 second (250 samples)
        if torch.rand(1).item() < self.prob:
            max_shift = 250
            # Generate different shift amounts for each item in the batch
            shifts = torch.randint(-max_shift, max_shift, (B, 1, 1), device=device)
            # Calculate new cyclic indices and gather
            idx = (torch.arange(L, device=device).view(1, 1, L) - shifts) % L
            aug_x = torch.gather(aug_x, 2, idx)

        return aug_x