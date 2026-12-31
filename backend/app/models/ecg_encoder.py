import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================
# DEPTHWISE SEPARABLE CONV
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
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


# =====================================================
# RESIDUAL BLOCK
# =====================================================

class ResidualDSBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=7, dilation=1):
        super().__init__()

        self.conv1 = DSConv1D(in_ch, out_ch, kernel_size, dilation)
        self.conv2 = DSConv1D(out_ch, out_ch, kernel_size, dilation)

        self.bn = nn.BatchNorm1d(out_ch)

        if in_ch != out_ch:
            self.shortcut = nn.Conv1d(in_ch, out_ch, 1, bias=False)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out = out + identity
        out = self.bn(out)
        return F.relu(out)


# =====================================================
# SE BLOCK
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
        w = x.mean(dim=-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


# =====================================================
# FINAL SSL + SEGMENTATION ENCODER
# =====================================================

class ECGEncoder(nn.Module):

    def __init__(self, base_ch=64):
        super().__init__()

        # -------- STEM --------
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_ch, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_ch),
            nn.ReLU(inplace=True)
        )

        # -------- HIERARCHY --------
        self.layer1 = ResidualDSBlock(base_ch, 128, dilation=1)
        self.layer2 = ResidualDSBlock(128, 128, dilation=2)

        self.layer3 = ResidualDSBlock(128, 256, dilation=2)
        self.layer4 = ResidualDSBlock(256, 256, dilation=4)
        self.layer5 = ResidualDSBlock(256, 256, dilation=4)

        # -------- ATTENTION --------
        self.se = SEBlock(256)

        # -------- MULTI-SCALE FUSION --------
        self.fusion = nn.Sequential(
            nn.Conv1d(128 + 256, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True)
        )

        # -------- GLOBAL HEAD --------
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, 256)
        self.out_channels = 256  
    # =====================================================
    # FORWARD
    # =====================================================

    def forward(self, x):
        """
        x: (B, 1, T)

        Returns:
            global_emb : (B, 256) → SSL
            features   : (B, 256, T') → segmentation
        """

        x = self.stem(x)

        x1 = self.layer1(x)   # fine features
        x2 = self.layer2(x1)

        x3 = self.layer3(x2)
        x4 = self.layer4(x3)
        x5 = self.layer5(x4)

        x5 = self.se(x5)

        # -------- ALIGN + FUSE --------
        if x2.shape[-1] != x5.shape[-1]:
            x2 = F.interpolate(x2, size=x5.shape[-1], mode='linear', align_corners=False)

        fused = self.fusion(torch.cat([x2, x5], dim=1))

        # -------- GLOBAL EMBEDDING --------
        pooled = self.pool(fused).squeeze(-1)
        global_emb = self.fc(pooled)

        return global_emb, fused