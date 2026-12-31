import torch
import torch.nn.functional as F
import numpy as np

class GPUPCGAugment(torch.nn.Module):
    """
    Production-ready GPU augmentation for PCG Self-Supervised Learning.
    Optimized for Barlow Twins stability and 15s cardiac windows.
    """
    def __init__(self, target_len=30000, sr=2000, prob=0.6):
        super().__init__()
        self.target_len = target_len
        self.sr = sr
        self.prob = prob  # High probability for SSL robustness

    @torch.no_grad()
    def add_baseline_wander(self, x):
        """Simulates low-freq drift (0.1Hz-0.5Hz) from breathing/movement."""
        B, C, T = x.shape
        t = torch.linspace(0, T/self.sr, T, device=x.device)
        
        # Reduced amplitude (0.02-0.08) to prevent signal washing out
        freq = torch.empty(B, 1, 1, device=x.device).uniform_(0.1, 0.5)
        phase = torch.empty(B, 1, 1, device=x.device).uniform_(0, 2 * np.pi)
        amp = torch.empty(B, 1, 1, device=x.device).uniform_(0.02, 0.08)
        
        wander = amp * torch.sin(2 * np.pi * freq * t + phase)
        return x + wander

    @torch.no_grad()
    def invert_and_gain(self, x):
        """Random polarity flip + Volume variation (0.6x to 1.4x)."""
        B, C, T = x.shape
        # Polarity
        mask = (torch.rand(B, 1, 1, device=x.device) > 0.5).float() * 2.0 - 1.0
        # Gain (Random volume)
        gain = torch.empty(B, 1, 1, device=x.device).uniform_(0.6, 1.4)
        return x * mask * gain

    @torch.no_grad()
    def add_adaptive_noise(self, x):
        """Noise scaled to the standard deviation of each specific batch member."""
        batch_std = torch.std(x, dim=-1, keepdim=True) + 1e-6
        noise_level = torch.rand(x.size(0), 1, 1, device=x.device) * 0.02
        noise = torch.randn_like(x) * (batch_std * noise_level)
        return x + noise

    @torch.no_grad()
    def time_shift(self, x):
        """Vectorized circular shift up to 2 seconds."""
        B, C, T = x.shape
        max_shift = int(0.15 * T) # 2.25s shift
        shifts = torch.randint(low=-max_shift, high=max_shift, size=(B,), device=x.device)
        
        idx = torch.arange(T, device=x.device).unsqueeze(0) - shifts.unsqueeze(1)
        idx = idx % T
        idx = idx.unsqueeze(1).expand(-1, C, -1)
        return torch.gather(x, 2, idx)

    @torch.no_grad()
    def adaptive_time_mask(self, x):
        """Masks small segments (0.5s total) to ensure S1/S2 rhythm remains visible."""
        B, C, T = x.shape
        # Using multiple small masks is better for PCG than one large mask
        num_masks = 3
        mask_len = int(T * 0.02) # ~0.3s per mask
        
        for _ in range(num_masks):
            starts = torch.randint(0, T - mask_len, (B, 1), device=x.device)
            idx = torch.arange(T, device=x.device).unsqueeze(0)
            mask = ~((idx >= starts) & (idx < starts + mask_len))
            x = x * mask.unsqueeze(1).float()
        return x

    @torch.no_grad()
    def bandpass_filter(self, x):
        """Fast FFT-based filter mimicking stethoscope frequency responses."""
        # Ensure float32 for FFT stability
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        
        B, C, T = x.shape
        X = torch.fft.rfft(x, dim=-1)
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sr).to(x.device)

        # Randomize low-cut (20-60Hz) and high-cut (300-600Hz)
        low = torch.randint(20, 60, (B,), device=x.device)
        high = torch.randint(300, 600, (B,), device=x.device)

        mask = (freqs >= low.view(-1, 1)) & (freqs <= high.view(-1, 1))
        X = X * mask.unsqueeze(1).float()
        
        out = torch.fft.irfft(X, n=T, dim=-1)
        return out.to(orig_dtype)

    def forward(self, x):
        """Apply the full pipeline for a single 'view'."""
        if torch.rand(1) > self.prob:
            return x # Return clean for identity path occasionally
            
        # 1. Essential Temporal/Spatial transforms
        x = self.invert_and_gain(x)
        x = self.time_shift(x)
        
        # 2. Additive Noises
        x = self.add_adaptive_noise(x)
        if torch.rand(1) < 0.5:
            x = self.add_baseline_wander(x)
            
        # 3. Frequency/Rhythm Distortion
        if torch.rand(1) < 0.6:
            x = self.bandpass_filter(x)
        if torch.rand(1) < 0.5:
            x = self.adaptive_time_mask(x)

        # 4. Final Normalization (Crucial for Barlow Twins)
        # Centers each sample to prevent exploding cross-correlation
        eps = 1e-6
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + eps)
        
        return x