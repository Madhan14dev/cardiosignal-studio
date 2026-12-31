import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ecg_encoder import ECGEncoder


# =====================================================
# SEGMENTATION MODEL
# =====================================================

# class ECGSegmentationModel(nn.Module):

#     def __init__(self, num_classes=3, freeze_encoder=True):
#         super().__init__()

#         # -------- PRETRAINED ENCODER --------
#         self.encoder = ECGEncoder()

#         if freeze_encoder:
#             for p in self.encoder.parameters():
#                 p.requires_grad = False

#         # -------- PROJECTION --------
#         enc_out = self.encoder.out_channels

#         self.proj = nn.Conv1d(enc_out, 128, kernel_size=1)

#         # -------- REFINEMENT --------
#         self.refine = nn.Sequential(
#             nn.Conv1d(128, 128, kernel_size=5, padding=2),
#             nn.BatchNorm1d(128),
#             nn.ReLU(inplace=True),

#             nn.Conv1d(128, 64, kernel_size=5, padding=2),
#             nn.BatchNorm1d(64),
#             nn.ReLU(inplace=True),
#         )

#         # -------- CLASSIFIER --------
#         self.classifier = nn.Conv1d(64, num_classes, kernel_size=1)

#     def forward(self, x):
#         """
#         x: (B,1,T)
#         """

#         # -------- ENCODER --------
#         _, features = self.encoder(x)   # (B,384,T/2)

#         # -------- PROJECT --------
#         x = self.proj(features)         # (B,128,T/2)

#         # -------- UPSAMPLE --------
#         x = F.interpolate(
#             x,
#             size=x.shape[-1] * 2,
#             mode="linear",
#             align_corners=False
#         )  # (B,128,T)

#         # -------- REFINE --------
#         x = self.refine(x)

#         # -------- CLASSIFY --------
#         logits = self.classifier(x)     # (B,num_classes,T)

#         return logits

class ECGSegmentationModel(nn.Module):

    def __init__(self, num_classes=3, freeze_encoder=True):
        super().__init__()

        # -------- ENCODER --------
        self.encoder = ECGEncoder()

        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False

        enc_out = self.encoder.out_channels

        # -------- HEAD (UNIFIED) --------
        self.head = nn.Sequential(
            nn.Conv1d(enc_out, 128, kernel_size=1),

            nn.Conv1d(128, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),

            nn.Conv1d(128, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            nn.Conv1d(64, num_classes, kernel_size=1)
        )

    def forward(self, x):

        _, features = self.encoder(x)

        x = F.interpolate(
            features,
            size=features.shape[-1] * 2,
            mode="linear",
            align_corners=False
        )

        logits = self.head(x)

        return logits