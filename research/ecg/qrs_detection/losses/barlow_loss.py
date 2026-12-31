import torch
import torch.nn as nn


# =====================================================
# BARLOW TWINS LOSS
# =====================================================

class BarlowTwinsLoss(nn.Module):
    def __init__(self, lambda_coeff=1/384):
        super().__init__()
        self.lambda_coeff = lambda_coeff

    def forward(self, z1, z2):
        """
        z1, z2: (B, D) projected embeddings
        """
        z1 = z1.float()
        z2 = z2.float()

        # eps = 1e-4
        # z1 = (z1 - z1.mean(0)) / (z1.std(0, unbiased=False) + eps)
        # z2 = (z2 - z2.mean(0)) / (z2.std(0, unbiased=False) + eps)

        N, D = z1.size()

        c = torch.mm(z1.T, z2) / N
        # diagonal (invariance)
        on_diag = ((torch.diagonal(c) - 1) ** 2).sum()
        off_diag = (self.off_diagonal(c) ** 2).sum()

        loss = on_diag + self.lambda_coeff * off_diag

        return loss

    @staticmethod
    def off_diagonal(x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
