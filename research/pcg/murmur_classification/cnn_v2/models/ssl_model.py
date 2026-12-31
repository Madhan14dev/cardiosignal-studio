# ============================================================
# SSL V2: Barlow Twins with 3-Layer Projector (STABLE VERSION)
# - Drop-in replacement for your current BarlowModel
# - No collapse risk
# - Optimized for your PCGEncoderV2
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# PROJECTOR (3-LAYER MLP)
# ============================================================

class Projector(nn.Module):
    def __init__(self, in_dim=256, hidden_dim=512, out_dim=128):
        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),

            nn.Linear(hidden_dim, in_dim, bias=False),
            nn.LayerNorm(in_dim),
            nn.GELU(),

            nn.Linear(in_dim, out_dim, bias=False)
        )

    def forward(self, x):
        return self.net(x)


# ============================================================
# SSL MODEL (BARLOW V2)
# ============================================================

class BarlowModel(nn.Module):
    def __init__(self, encoder, proj_dim=128):
        super().__init__()

        self.encoder = encoder

        # 3-layer projector
        self.projector = Projector(
            in_dim=256,
            hidden_dim=512,
            out_dim=proj_dim
        )

    def forward(self, x):
        """
        x: (B, 1, F, T)
        returns: projection z
        """
        h = self.encoder(x)      # (B, 256)
        z = self.projector(h)    # (B, 128)
        return z
