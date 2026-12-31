import torch
import torch.nn as nn

class BarlowTwinsLoss(nn.Module):
    """
    Advanced Barlow Twins Loss for Redundancy Reduction.
    
    The loss enforces the cross-correlation matrix of two augmented views 
    to be close to the identity matrix. This ensures:
    1. Invariance: Diagonal elements are 1 (views of the same signal match).
    2. Redundancy Reduction: Off-diagonal elements are 0 (features are decorrelated).
    """
    def __init__(self, lambd=0.0051):
        """
        Args:
            lambd (float): Weight for the off-diagonal (redundancy reduction) term.
                           Standard values range from 0.005 to 0.0051.
        """
        super().__init__()
        self.lambd = lambd

    def forward(self, z1, z2):
        # z1, z2 shapes: (Batch, Projector_Dim)
        batch_size = z1.size(0)
        feature_dim = z1.size(1)

        # 1. Standardize embeddings along the batch dimension (Mean=0, Std=1)
        # This is critical to prevent the loss from exploding or collapsing.
        z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-8)
        z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-8)

        # 2. Compute the cross-correlation matrix
        # Square matrix of size (feature_dim x feature_dim)
        c = torch.mm(z1_norm.T, z2_norm) / batch_size

        # 3. Calculate Loss components
        # Diagonal elements: Should be 1.0 (High correlation for positive pairs)
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
        
        # Off-diagonal elements: Should be 0.0 (Zero correlation between different features)
        off_diag = self.off_diagonal(c).pow_(2).sum()
        
        # Total Loss = Invariance Term + lambda * Redundancy Reduction Term
        loss = on_diag + self.lambd * off_diag
        
        return loss

    def off_diagonal(self, x):
        """Returns a flattened view of the off-diagonal elements of a square matrix."""
        n, m = x.shape
        assert n == m, "Cross-correlation matrix must be square."
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()