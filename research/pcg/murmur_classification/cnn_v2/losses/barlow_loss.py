import torch
import torch.nn as nn

class BarlowTwinsLoss(nn.Module):
    def __init__(self, lambda_coeff=5e-3):
        super().__init__()
        self.lambda_coeff = lambda_coeff

    def forward(self, z1, z2):
        B, D = z1.size()

        # normalize (critical for stability)
        z1 = (z1 - z1.mean(0)) / (z1.std(0) + 1e-9)
        z2 = (z2 - z2.mean(0)) / (z2.std(0) + 1e-9)

        # cross-correlation matrix
        c = torch.mm(z1.T, z2) / B

        # diagonal loss
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()

        # off-diagonal loss
        off_diag = self.off_diagonal(c).pow_(2).sum()

        loss = on_diag + self.lambda_coeff * off_diag
        return loss

    @staticmethod
    def off_diagonal(x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()