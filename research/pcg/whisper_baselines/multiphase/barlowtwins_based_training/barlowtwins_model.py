import torch
import torch.nn as nn
import torch.nn.functional as F
from models.quartznet_encoder import QuartzNetEncoder

import torch.nn as nn

class BarlowTwinsProjector(nn.Module):
    """
    Optimized High-dimensional MLP projector for PCG Redundancy Reduction.
    
    This architecture maps the 128-dim QuartzNet embedding into a 2048-dim space.
    The final BatchNorm (affine=False) is the mathematical anchor that prevents 
    the loss from exploding by centering the cross-correlation matrix.
    """
    def __init__(self, in_dim=128, proj_hidden=2048, proj_out=2048):
        super().__init__()

        # 3-Layer MLP with Batch Normalization and ReLU
        # Using bias=False before BN layers to reduce redundant parameters
        self.net = nn.Sequential(
            # Layer 1: Expansion
            nn.Linear(in_dim, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.ReLU(inplace=True),
            
            # Layer 2: Bottleneck/Feature Transformation
            nn.Linear(proj_hidden, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.ReLU(inplace=True),
            
            # Layer 3: Output Projection
            nn.Linear(proj_hidden, proj_out, bias=False),
            # CRITICAL: affine=False ensures the output features are strictly 
            # unit variance and zero mean, which is required for the 
            # Barlow Twins cross-correlation matrix to stay bounded.
            nn.BatchNorm1d(proj_out, affine=False)
        )

    def forward(self, x):
        # QuartzNet outputs are often (B, C, T). 
        # If your encoder output isn't already pooled, add a pooling layer here.
        if x.dim() > 2:
            x = x.mean(dim=-1) # Global Average Pooling over time
            
        return self.net(x)

class BarlowTwins(nn.Module):
    """
    Complete Barlow Twins wrapper for PCG Heart Sound SSL.
    Optimized for 15s (30,000 sample) windows.
    """
    def __init__(self, encoder=None):
        super().__init__()

        # Backbone: Your 1D-CNN QuartzNet
        # Standard output is (B, 128) after the GAP and FC layers
        self.encoder = encoder if encoder is not None else QuartzNetEncoder()

        # Projector: Discarded after Phase 1 pretraining
        self.projector = BarlowTwinsProjector(
            in_dim=128, 
            proj_hidden=1024, 
            proj_out=1024
        )

    def forward(self, x1, x2=None):
        """
        Forward pass for SSL Training.
        Input: Two augmented 'views' of the same heart sound chunk.
        """
        if x2 is not None:
            # Phase 1: Pretraining Path
            z1 = self.projector(self.encoder(x1))
            z2 = self.projector(self.encoder(x2))
            return z1, z2
        else:
            # Phase 2 / Inference: Encoder only
            return self.encoder(x1)

    def get_backbone(self):
        return self.encoder