import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    def __init__(self, in_dim=128, hidden_dim=256, proj_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, proj_dim)
        )

    def forward(self, x):
        return self.net(x)


class SimCLRModel(nn.Module):
    def __init__(self, encoder):
        super().__init__()

        self.encoder = encoder
        self.projector = ProjectionHead()

    def forward(self, x, return_features=False):
        """
        x: (B, 1, T)

        return:
            z → for SSL loss
            h → for downstream tasks (optional)
        """

        h = self.encoder(x)        # (B, 128)
        z = self.projector(h)      # (B, proj_dim)

        z = F.normalize(z, dim=1)

        if return_features:
            return h, z

        return z