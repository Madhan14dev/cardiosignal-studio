# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from models.quartznet_blocks import QuartzBlock

# class QuartzNetEncoder(nn.Module):
#     def __init__(self, in_channels=1, feat_dim=256):
#         super().__init__()

#         self.stem = nn.Sequential(
#             nn.Conv1d(in_channels, 64, kernel_size=51, stride=2, padding=25),
#             nn.BatchNorm1d(64),
#             nn.ReLU()
#         )

#         self.blocks = nn.Sequential(
#             QuartzBlock(64, 128, kernel_size=51, R=3),
#             QuartzBlock(128, 256, kernel_size=101, R=3),
#             QuartzBlock(256, 256, kernel_size=101, R=3),
#             QuartzBlock(256, 256, kernel_size=101, R=3),
#         )

#         self.context = nn.Sequential(
#             nn.Conv1d(256, feat_dim, kernel_size=1),
#             nn.BatchNorm1d(feat_dim),
#             nn.ReLU()
#         )
        
#         self.gate = nn.Sequential(
#             nn.Conv1d(feat_dim, feat_dim, kernel_size=1),
#             nn.Sigmoid()
#         )

#         self.pool = nn.AdaptiveAvgPool1d(1)

#     def forward(self, x):
#         x = self.stem(x)
#         x = self.blocks(x)
#         x = self.context(x)

#         gate = self.gate(x)
#         x = x * gate

#         x = self.pool(x)
#         return torch.flatten(x, 1)

import torch
import torch.nn as nn
from models.quartznet_blocks import QuartzBlock


class QuartzNetEncoder(nn.Module):
    def __init__(self, in_channels=1, feat_dim=384):
        super().__init__()

        # -------------------------------
        # STEM (better initial capture)
        # -------------------------------
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=33, stride=2, padding=16),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )

        # -------------------------------
        # BLOCK STACK (hierarchical)
        # -------------------------------
        self.blocks = nn.Sequential(

            # Local features
            QuartzBlock(64, 128, kernel_size=33, R=3, dilation=1, dropout=0.1),

            # Short-mid temporal
            QuartzBlock(128, 192, kernel_size=39, R=3, dilation=1, dropout=0.1),

            # Mid-level abstraction
            QuartzBlock(192, 256, kernel_size=51, R=4, dilation=2, dropout=0.15),

            # Larger context
            QuartzBlock(256, 256, kernel_size=63, R=4, dilation=2, dropout=0.15),

            # Long-range dependencies
            QuartzBlock(256, 384, kernel_size=75, R=5, dilation=3, dropout=0.2),

            # # High-level semantic features
            # QuartzBlock(384, 512, kernel_size=87, R=5, dilation=3, dropout=0.2),
        )

        # -------------------------------
        # CONTEXT REFINEMENT
        # -------------------------------
        self.context = nn.Sequential(
            nn.Conv1d(384, 384, kernel_size=1),
            nn.BatchNorm1d(384),
            nn.ReLU(),

            nn.Conv1d(384, feat_dim, kernel_size=1),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU()
        )

        # -------------------------------
        # ATTENTION 
        # -------------------------------
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(feat_dim, feat_dim // 8),
            nn.ReLU(),
            nn.Linear(feat_dim // 8, feat_dim),
            nn.Sigmoid()
        )

        # -------------------------------
        # GLOBAL POOL
        # -------------------------------
        self.pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        """
        Input: (B, 1, 30000)
        Output: (B, feat_dim)
        """
        x = self.stem(x)
        x = self.blocks(x)
        x = self.context(x)

        # Channel attention
        w = self.se(x).unsqueeze(-1)
        x = x * w

        x = self.pool(x)
        return torch.flatten(x, 1)
