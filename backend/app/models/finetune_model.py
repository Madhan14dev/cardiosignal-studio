# ============================================================
# PCG CLASSIFIER
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F
from app.models.cnn_encoder import PCGEncoder

class RefineBlock(nn.Module):
    def __init__(self, dim=256, dropout=0.2):
        super().__init__()

        self.norm = nn.LayerNorm(dim)

        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return x + self.proj(self.norm(x))

class PCGClassifier(nn.Module):
    def __init__(self, encoder, num_classes=2):
        super().__init__()

        self.encoder = encoder

        # ----------------------------------------------------
        # FEATURE REFINEMENT
        # ----------------------------------------------------
        self.refine = RefineBlock(dim=256, dropout=0.2)

        # ----------------------------------------------------
        # CLASSIFIER HEAD (DEEP + STABLE)
        # ----------------------------------------------------
        self.classifier = nn.Sequential(

            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),

            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        h = self.encoder(x)          # (B, 256)

        h = self.refine(h)           # refinement
        logits = self.classifier(h)

        return logits

    # --------------------------------------------------------
    # TRAINING CONTROL
    # --------------------------------------------------------

    def freeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = False

    def unfreeze_encoder(self):
        for p in self.encoder.parameters():
            p.requires_grad = True