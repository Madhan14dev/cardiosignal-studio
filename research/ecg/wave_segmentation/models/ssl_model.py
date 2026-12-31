import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ecg_encoder import ECGEncoder


# =====================================================
# PROJECTION HEAD (TCL-OPTIMIZED)
# =====================================================

class ProjectionHead(nn.Module):
    """
    Lightweight but stable
    Avoid overfitting projector
    """

    def __init__(self, in_dim=256, hidden_dim=256, out_dim=128):
        super().__init__()

        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.act = nn.ReLU(inplace=True)

        self.fc2 = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.fc2(x)

        return F.normalize(x, dim=1)


# =====================================================
# SSL TCL MODEL
# =====================================================

class SSLTCLModel(nn.Module):
    """
    Outputs:
        z → contrastive space
        h → encoder global embedding
        f → temporal features (for segmentation)
    """

    def __init__(self):
        super().__init__()

        self.encoder = ECGEncoder()
        self.projector = ProjectionHead()

    def forward(self, x):
        """
        x: (B, 1, T)
        """

        # -------- ENCODER --------
        global_emb, features = self.encoder(x)

        # -------- PROJECTOR --------
        z = self.projector(global_emb)

        return {
            "z": z,                  # (B, 128)
            "h": global_emb,         # (B, 256)
            "features": features     # (B, 256, T')
        }