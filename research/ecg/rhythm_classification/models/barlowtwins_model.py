import torch
import torch.nn as nn
from models.quartznet_encoder import QuartzNetEncoder

class BarlowTwinsProjector(nn.Module):
    """
    Advanced Projection Head optimized for Barlow Twins.
    
    Key Improvements:
    1. Increased Dimensionality: From 64 to 2048+ to allow for 
       better feature decorrelation.
    2. Batch Normalization: Critical for stabilizing the cross-correlation matrix.
    3. Three-Layer Depth: Standard for state-of-the-art SSL encoders.
    """
    def __init__(self, in_dim=128, proj_hidden=2048, proj_out=2048):
        super().__init__()

        # Barlow Twins performs best with a projector that is much larger 
        # than the encoder's output.
        self.net = nn.Sequential(
            # Layer 1: Expansion
            nn.Linear(in_dim, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.ReLU(inplace=True),
            
            # Layer 2: Representation Refinement
            nn.Linear(proj_hidden, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.ReLU(inplace=True),
            
            # Layer 3: Final Projection
            # Note: No ReLU on the final layer to preserve the full distribution
            nn.Linear(proj_hidden, proj_out, bias=False),
            nn.BatchNorm1d(proj_out, affine=False) 
        )

    def forward(self, x):
        return self.net(x)

class BarlowTwinsModel(nn.Module):
    """
    Complete Barlow Twins wrapper for the QuartzNet Encoder.
    Optimized for ECG/Audio redundancy reduction.
    """
    def __init__(self, encoder=None, proj_out=2048):
        super().__init__()
        
        # Initialize with your provided QuartzNetEncoder
        self.encoder = encoder if encoder is not None else QuartzNetEncoder()
        
        # High-level projection head
        self.projector = BarlowTwinsProjector(
            in_dim=128,        # Output of your QuartzNet .fc layer
            proj_hidden=2048, 
            proj_out=proj_out
        )

    def forward(self, x1, x2=None):
        """
        Supports two modes:
        1. Training: Pass (x1, x2) augmented views.
        2. Inference/Linear Probing: Pass only x1 to get the backbone features.
        """
        if x2 is not None:
            # Training path (SSL logic)
            z1 = self.projector(self.encoder(x1))
            z2 = self.projector(self.encoder(x2))
            return z1, z2
        else:
            # Inference path (Encoder only)
            return self.encoder(x1)

    def get_encoder(self):
        """Utility to extract the 50MB backbone after pretraining."""
        return self.encoder