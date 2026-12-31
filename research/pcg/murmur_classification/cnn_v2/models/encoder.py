# ============================================================
# PCG ENCODER
# - Multi-Scale Conv
# - Residual Blocks + SE Attention
# - Temporal Transformer (Lightweight)
# - Drop-in replacement for SSL + Finetune
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================
# CONFIG
# ============================================================

class Config:
    in_channels = 1
    base_channels = 64
    embed_dim = 256
    num_heads = 4
    num_transformer_layers = 2
    dropout = 0.1

# ============================================================
# SE BLOCK
# ============================================================

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction, bias=False)
        self.fc2 = nn.Linear(channels // reduction, channels, bias=False)

    def forward(self, x):
        b, c, _, _ = x.size()
        y = F.adaptive_avg_pool2d(x, 1).view(b, c)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y)).view(b, c, 1, 1)
        return x * y


# ============================================================
# RESIDUAL BLOCK WITH SE
# ============================================================

class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)

        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.se = SEBlock(out_ch)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch)
            )

    def forward(self, x):
        identity = self.shortcut(x)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)

        out += identity
        return F.relu(out)


# ============================================================
# MULTI-SCALE CONV BLOCK
# ============================================================

class MultiScaleBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()

        self.branch1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.branch2 = nn.Conv2d(in_ch, out_ch, kernel_size=7, padding=3)
        self.branch3 = nn.Conv2d(in_ch, out_ch, kernel_size=15, padding=7)

        self.bn = nn.BatchNorm2d(out_ch * 3)

    def forward(self, x):
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)

        out = torch.cat([b1, b2, b3], dim=1)
        return F.relu(self.bn(out))


# ============================================================
# TEMPORAL TRANSFORMER
# ============================================================

class TemporalTransformer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers, dropout):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 2,
            dropout=dropout,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, x):
        # x: (B, C, T)
        x = x.permute(0, 2, 1)  # (B, T, C)
        x = self.transformer(x)
        return x.mean(dim=1)  # Global temporal pooling


# ============================================================
# MAIN ENCODER
# ============================================================

class PCGEncoder(nn.Module):
    def __init__(self, config=Config()):
        super().__init__()

        self.config = config

        # Multi-scale input block
        self.multi_scale = MultiScaleBlock(config.in_channels, config.base_channels)

        in_ch = config.base_channels * 3

        # Residual stack
        self.layer1 = ResidualBlock(in_ch, 128, stride=2)
        self.layer2 = ResidualBlock(128, 256, stride=2)
        self.layer3 = ResidualBlock(256, config.embed_dim, stride=2)

        # Frequency pooling (collapse mel dimension)
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

        # Temporal transformer
        self.temporal_model = TemporalTransformer(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            num_layers=config.num_transformer_layers,
            dropout=config.dropout
        )

    def forward(self, x):
        # x: (B, 1, F, T)

        x = self.multi_scale(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # Collapse frequency dimension
        x = self.freq_pool(x)  # (B, C, 1, T)
        x = x.squeeze(2)       # (B, C, T)

        # Temporal modeling
        x = self.temporal_model(x)  # (B, C)

        return x


# ============================================================
# TEST RUN
# ============================================================

# if __name__ == "__main__":
#     device = "cuda" if torch.cuda.is_available() else "cpu"

#     model = PCGEncoderV2().to(device)
#     dummy = torch.randn(4, 1, 64, 300).to(device)

#     with torch.no_grad():
#         out = model(dummy)

#     print("Output shape:", out.shape)  # Expected: (B, 256)