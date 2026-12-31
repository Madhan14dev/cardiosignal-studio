import torch.nn as nn
from models.encoder import PCGEncoder


class BarlowModel(nn.Module):
    def __init__(self, proj_dim=128):
        super().__init__()

        self.encoder = PCGEncoder(out_dim=256)

        self.projector = nn.Sequential(
            nn.Linear(256, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, proj_dim)
        )

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return z
