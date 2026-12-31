import torch
import torch.nn as nn

class BarlowTwinsLoss(nn.Module):
    """
    Advanced Barlow Twins Loss for Redundancy Reduction.
    
    This loss function enforces:
    1. Invariance: The diagonal elements of the cross-correlation matrix are 1.
    2. Redundancy Reduction: The off-diagonal elements are 0.
    """
    def __init__(self, lambd=0.0051):
        """
        Args:
            lambd (float): Weight for the off-diagonal (redundancy reduction) term.
                           Standard value is 0.0051 for high-dim projectors.
        """
        super().__init__()
        self.lambd = lambd

    def forward(self, z1, z2):
        # z1, z2 shape: (Batch, Projector_Dim)
        # For your setup, Projector_Dim should be 2048
        batch_size = z1.size(0)
        
        # 1. Normalize embeddings along the batch dimension
        # Standardize to Mean=0 and Std=1 to stabilize the correlation matrix
        z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-8)
        z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-8)

        # 2. Compute the Cross-Correlation Matrix (Size: Proj_Dim x Proj_Dim)
        # Represents the correlation between every feature pair across the two views
        c = torch.mm(z1_norm.T, z2_norm) / batch_size

        # 3. Calculate Loss components
        # Diagonal elements: Should be 1.0 (Positive correlation for identical samples)
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        
        # Off-diagonal elements: Should be 0.0 (Zero correlation between different features)
        off_diag = self.off_diagonal(c).pow_(2).sum()
        
        # Total Loss = Invariance Term + (lambda * Redundancy Term)
        loss = on_diag + self.lambd * off_diag
        
        return loss

    def off_diagonal(self, x):
        """Returns a flattened view of the off-diagonal elements of a square matrix."""
        n, m = x.shape
        assert n == m, "Cross-correlation matrix must be square."
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()