import torch
import torch.nn as nn
from models.quartznet_encoder import QuartzNetEncoder


class ProjectionHead(nn.Module):

    def __init__(self, in_dim=128, proj_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(),
            nn.Linear(128, proj_dim)
        )

    def forward(self, x):
        return self.net(x)


class SimCLRModel(nn.Module):

    def __init__(self, encoder):
        super().__init__()

        self.encoder = encoder
        self.projector = ProjectionHead()

    def forward(self, x):

        h = self.encoder(x)     # (B,128)
        z = self.projector(h)   # (B,64)

        z = nn.functional.normalize(z, dim=1)

        return z