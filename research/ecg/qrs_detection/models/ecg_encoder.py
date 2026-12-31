# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# # =====================================================
# # DEPTHWISE SEPARABLE CONV (QuartzNet style)
# # =====================================================

# class DSConv1D(nn.Module):
#     def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
#         super().__init__()

#         padding = (kernel_size // 2) * dilation

#         self.depthwise = nn.Conv1d(
#             in_ch, in_ch,
#             kernel_size=kernel_size,
#             padding=padding,
#             dilation=dilation,
#             groups=in_ch,
#             bias=False
#         )

#         self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
#         self.bn = nn.BatchNorm1d(out_ch)
#         self.relu = nn.ReLU(inplace=True)

#     def forward(self, x):
#         x = self.depthwise(x)
#         x = self.pointwise(x)
#         x = self.bn(x)
#         return self.relu(x)


# # =====================================================
# # RESIDUAL BLOCK
# # =====================================================

# class ResidualDSBlock(nn.Module):
#     def __init__(self, in_ch, out_ch, kernel_size=7, dilation=1):
#         super().__init__()

#         self.conv1 = DSConv1D(in_ch, out_ch, kernel_size, dilation)
#         self.conv2 = DSConv1D(out_ch, out_ch, kernel_size, dilation)

#         if in_ch != out_ch:
#             self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1)
#         else:
#             self.shortcut = nn.Identity()

#     def forward(self, x):
#         identity = self.shortcut(x)
#         out = self.conv1(x)
#         out = self.conv2(out)
#         return F.relu(out + identity)


# # =====================================================
# # SSL ECG ENCODER
# # =====================================================

# class ECGSSL_Encoder(nn.Module):
#     """
#     Stage 1 SSL Encoder
#     - High temporal resolution
#     - No task bias
#     """

#     def __init__(self, base_ch=64):
#         super().__init__()

#         # ---------------- STEM (NO AGGRESSIVE DOWNSAMPLING) ----------------
#         self.stem = nn.Sequential(
#             nn.Conv1d(1, base_ch, kernel_size=7, padding=3, stride=1),
#             nn.BatchNorm1d(base_ch),
#             nn.ReLU(inplace=True)
#         )

#         # ---------------- TEMPORAL STACK ----------------
#         self.layer1 = ResidualDSBlock(base_ch, 128, dilation=1)
#         self.layer2 = ResidualDSBlock(128, 128, dilation=2)
#         self.layer3 = ResidualDSBlock(128, 256, dilation=4)
#         self.layer4 = ResidualDSBlock(256, 256, dilation=8)
#         self.layer5 = ResidualDSBlock(256, 256, dilation=16)

#         # ---------------- GLOBAL POOL (for SSL embedding) ----------------
#         self.global_pool = nn.AdaptiveAvgPool1d(1)

#         # ---------------- PROJECTION HEAD ----------------
#         self.projector = nn.Sequential(
#             nn.Linear(256, 256),
#             nn.BatchNorm1d(256),
#             nn.ReLU(inplace=True),

#             nn.Linear(256, 128),
#             nn.BatchNorm1d(128)
#         )

#     # =====================================================
#     # FORWARD
#     # =====================================================

#     def forward(self, x):
#         """
#         x: (B, 1, T)

#         Returns:
#             z: projection (for SSL loss)
#             features: temporal features (for later fine-tuning)
#         """

#         x = self.stem(x)

#         x = self.layer1(x)
#         x = self.layer2(x)
#         x = self.layer3(x)
#         x = self.layer4(x)
#         x = self.layer5(x)

#         features = x   # retain full temporal map

#         pooled = self.global_pool(x).squeeze(-1)  # (B, C)

#         z = self.projector(pooled)

#         return z, features

import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================
# DEPTHWISE SEPARABLE CONV (Improved)
# =====================================================

class DSConv1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1):
        super().__init__()

        padding = (kernel_size // 2) * dilation

        self.depthwise = nn.Conv1d(
            in_ch, in_ch,
            kernel_size=kernel_size,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=False
        )

        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.relu(x)


# =====================================================
# RESIDUAL BLOCK
# =====================================================

class ResidualDSBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7, dilation=1):
        super().__init__()

        self.conv1 = DSConv1D(in_ch, out_ch, kernel_size, dilation)
        self.conv2 = DSConv1D(out_ch, out_ch, kernel_size, dilation)
        self.post_bn = nn.BatchNorm1d(out_ch)
        if in_ch != out_ch:
            self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        out = self.post_bn(out)
        return F.relu(out)


# =====================================================
# SE BLOCK (Channel Attention)
# =====================================================

class SEBlock(nn.Module):
    def __init__(self, ch, reduction=8):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(ch, ch // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = x.mean(dim=-1)              # (B, C)
        w = self.fc(w).unsqueeze(-1)    # (B, C, 1)
        w = torch.clamp(w, 0.1, 1.0)
        return x * w


# =====================================================
# IMPROVED ECG SSL ENCODER
# =====================================================

class ECGSSL_Encoder(nn.Module):
    """
    Improved SSL Encoder:
    - Increased capacity
    - Better feature expressiveness
    - Channel attention (SE)
    - No premature compression
    """

    def __init__(self, base_ch=96):
        super().__init__()

        # ---------------- STEM ----------------
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_ch, kernel_size=7, padding=3, stride=2, bias=False),
            nn.BatchNorm1d(base_ch),
            nn.ReLU(inplace=True)
        )

        # ---------------- FEATURE STACK ----------------
        self.layer1 = ResidualDSBlock(base_ch, 192, dilation=1)
        self.layer2 = ResidualDSBlock(192, 192, dilation=2)
        self.layer3 = ResidualDSBlock(192, 384, dilation=4)
        self.layer4 = ResidualDSBlock(384, 384, dilation=8)
        self.layer5 = ResidualDSBlock(384, 384, dilation=8)

        # ---------------- ATTENTION ----------------
        self.se = SEBlock(384)

        # ---------------- FEATURE AMPLIFICATION ----------------
        self.pre_pool = nn.Sequential(
            nn.Conv1d(384, 512, kernel_size=1, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 384, kernel_size=1, bias=False),
            nn.BatchNorm1d(384),
            nn.ReLU(inplace=True)
        )

        # ---------------- GLOBAL POOL ----------------

        self.global_pool = nn.AdaptiveAvgPool1d(1)

    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x):
        """
        x: (B, 1, T)

        Returns:
            z: SSL embedding
            features: temporal feature map
        """

        x = self.stem(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)

        # Channel attention
        x = self.se(x)

        # Feature amplification
        x = self.pre_pool(x)

        features = x

        pooled = self.global_pool(x).squeeze(-1)  # (B, 384)

        return pooled, features