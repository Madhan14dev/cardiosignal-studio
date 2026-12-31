import torch
import torch.nn as nn
from models.quartznet_blocks import QuartzBlock

class QuartzNetEncoder(nn.Module):
    """
    Micro-QuartzNet optimized for 1D ECG (2500 samples).
    Outputs a flat 128-dim embedding for SimCLR and AFIB classification.
    """
    def __init__(self):
        super().__init__()

        # 1. ECG Stem (Input channels = 1)
        self.C1 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=33, stride=2, padding=16),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        # 2. Reduced Block Config for 2500-length signals
        # (in_channels, out_channels, kernel_size)
        block_cfg = [
            (64, 64, 33),   # Stage 1
            (64, 128, 39),  # Stage 2
            (128, 256, 51), # Stage 3
        ]

        blocks = []
        for in_ch, out_ch, k in block_cfg:
            # R=3 instead of 5 to prevent over-smoothing the ECG
            blocks.append(QuartzBlock(in_ch, out_ch, kernel_size=k, R=3))
            
        self.blocks = nn.Sequential(*blocks)

        # 3. Final Temporal Aggregation
        self.C2 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=51, padding=25),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        # 4. Global Average Pooling & Projection
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, 128) # Forces the exact SimCLR dimension

    def forward(self, x):
        # Input: (Batch, 1, 2500)
        x = self.C1(x)
        x = self.blocks(x)
        x = self.C2(x)
        
        # Pool temporal dimension: (Batch, 256, 1)
        x = self.gap(x)
        
        # Flatten: (Batch, 256)
        x = x.squeeze(-1)
        
        # Project to embedding: (Batch, 128)
        x = self.fc(x)
        
        return x