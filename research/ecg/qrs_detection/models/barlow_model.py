import torch
import torch.nn as nn
from models.ecg_encoder import ECGSSL_Encoder as ECGEncoder


# =====================================================
# PROJECTOR (STABLE + SCALABLE)
# =====================================================

class BarlowTwinsProjector(nn.Module):
    def __init__(self, in_dim, proj_hidden=512, proj_out=512):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.ReLU(inplace=True),

            nn.Linear(proj_hidden, proj_hidden, bias=False),
            nn.BatchNorm1d(proj_hidden),
            nn.ReLU(inplace=True),

            nn.Linear(proj_hidden, proj_out, bias=False),
            nn.BatchNorm1d(proj_out, affine=False)
        )

    def forward(self, x):
        z = self.net(x)
        return z


# =====================================================
# BARLOW TWINS MODEL
# =====================================================

class BarlowTwinsModel(nn.Module):
    def __init__(self, encoder=None, proj_hidden=512, proj_out=512):
        super().__init__()

        # ---------------- ENCODER ----------------
        self.encoder = encoder if encoder is not None else ECGEncoder()

        # dynamically infer encoder output dim
        self.encoder_dim = self._infer_encoder_dim()

        # ---------------- PROJECTOR ----------------
        self.projector = BarlowTwinsProjector(
            in_dim=self.encoder_dim,
            proj_hidden=proj_hidden,
            proj_out=proj_out
        )

    # =====================================================
    # UTIL: INFER ENCODER DIM
    # =====================================================

    def _infer_encoder_dim(self):
        with torch.no_grad():
            dummy = torch.randn(2, 1, 3750)  # ECG shape: (B, 1, T)
            out = self.encoder(dummy)

            # Encoder returns (z, features) - z is the projection embedding
            if isinstance(out, tuple):
                out = out[0]  # z: (B, embedding_dim)

            return out.shape[-1]

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x1, x2=None):
        """
        Modes:
        - SSL training: (x1, x2) -> (z1, z2)
        - Feature extraction: (x1) -> features
        """

        if x2 is not None:
            # -------- Encoder Forward --------
            z1, _ = self.encoder(x1)  # (B, embedding_dim)
            z2, _ = self.encoder(x2)  # (B, embedding_dim)

            # -------- Projector --------
            h1 = self.projector(z1)
            h2 = self.projector(z2)

            return h1, h2

        else:
            # -------- Feature Extraction Mode --------
            _, features = self.encoder(x1)
            return features

    # =====================================================
    # UTILITY
    # =====================================================

    def get_encoder(self):
        return self.encoder