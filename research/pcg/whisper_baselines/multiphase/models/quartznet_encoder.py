import torch
import torch.nn as nn
from models.quartznet_blocks import QuartzBlock

class QuartzNetEncoder(nn.Module):
    """
    PCG-optimized QuartzNet encoder
    """

    def __init__(self):
        super().__init__()

        # 🔹 STEM (more aggressive downsampling)
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=51, stride=2, padding=25),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        # 🔹 BLOCK CONFIG (PCG tuned)
        self.blocks = nn.Sequential(

            QuartzBlock(64, 128, kernel_size=101, R=3),
            QuartzBlock(128, 256, kernel_size=151, R=3),

            # Add dilation manually inside block (we'll extend block)
            QuartzBlock(256, 384, kernel_size=151, R=3),
            QuartzBlock(384, 512, kernel_size=201, R=3),

            QuartzBlock(512, 512, kernel_size=201, R=3),
        )

        # 🔹 CONTEXT AGGREGATION
        self.context = nn.Sequential(
            nn.Conv1d(512, 512, kernel_size=201, padding=100),
            nn.BatchNorm1d(512),
            nn.ReLU()
        )

        # 🔹 GLOBAL POOL
        self.gap = nn.AdaptiveAvgPool1d(1)

        # 🔹 PROJECTION (embedding)
        self.fc = nn.Linear(512, 128)

    def forward(self, x):
        # x: (B, 1, T)

        x = self.stem(x)
        x = self.blocks(x)
        x = self.context(x)

        x = self.gap(x).squeeze(-1)
        x = self.fc(x)

        return x