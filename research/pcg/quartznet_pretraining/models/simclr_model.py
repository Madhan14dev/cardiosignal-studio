import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    def __init__(self, in_dim=256, hidden_dim=256, proj_dim=128):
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

        h = self.encoder(x)        
        z = self.projector(h)     

        z = F.normalize(z, dim=1)

        if return_features:
            return h, z

        return z

# import torch
# import torch.nn as nn
# import torch.nn.functional as F


# # --------------------------------------------------
# # Projection Head (FIXED)
# # --------------------------------------------------
# class ProjectionHead(nn.Module):
#     def __init__(self, in_dim=384, hidden_dim=384, proj_dim=128):
#         super().__init__()

#         self.net = nn.Sequential(
#             nn.Linear(in_dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.ReLU(inplace=True),

#             nn.Linear(hidden_dim, proj_dim)
#         )

#     def forward(self, x):
#         return self.net(x)


# # --------------------------------------------------
# # Predictor Head (stabilizes training)
# # --------------------------------------------------
# class Predictor(nn.Module):
#     def __init__(self, dim=128, hidden_dim=256):
#         super().__init__()

#         self.net = nn.Sequential(
#             nn.Linear(dim, hidden_dim),
#             nn.BatchNorm1d(hidden_dim),
#             nn.ReLU(inplace=True),

#             nn.Linear(hidden_dim, dim)
#         )

#     def forward(self, x):
#         return self.net(x)


# # --------------------------------------------------
# # Improved SimCLR Model
# # --------------------------------------------------
# class SimCLRModel(nn.Module):
#     def __init__(self, encoder, use_predictor=False):
#         super().__init__()

#         self.encoder = encoder
#         self.projector = ProjectionHead(in_dim=384)

#         self.use_predictor = use_predictor
#         if use_predictor:
#             self.predictor = Predictor()

#     def forward(self, x, return_features=False):

#         # -------------------------------
#         # Encoder (representation space)
#         # -------------------------------
#         h = self.encoder(x)  # (B, 512)

#         # -------------------------------
#         # Projection space
#         # -------------------------------
#         z = self.projector(h)  # (B, 128)

#         # Normalize for contrastive loss
#         z = F.normalize(z, dim=1)

#         # predictor (BYOL-style stabilization)
#         if self.use_predictor:
#             p = self.predictor(z)
#             p = F.normalize(p, dim=1)
#         else:
#             p = None

#         if return_features:
#             return h, z, p

#         return z if p is None else (z, p)