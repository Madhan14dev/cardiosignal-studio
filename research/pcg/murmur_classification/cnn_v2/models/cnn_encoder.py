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
import math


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
# RoPE position encoding (for temporal transformer)
# ============================================================
class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_seq_len=4096):
        super().__init__()

        assert dim % 2 == 0, "RoPE dimension must be even"

        inv_freq = 1.0 / (
            10000 ** (torch.arange(0, dim, 2).float() / dim)
        )

        positions = torch.arange(max_seq_len).float()

        sinusoid = torch.einsum("i,j->ij", positions, inv_freq)

        sin = sinusoid.sin()
        cos = sinusoid.cos()

        self.register_buffer("sin", sin)
        self.register_buffer("cos", cos)

    def rotate_half(self, x):
        x1 = x[..., ::2]
        x2 = x[..., 1::2]

        return torch.stack((-x2, x1), dim=-1).flatten(-2)

    def forward(self, x):
        """
        x: (B, T, C)
        """

        seq_len = x.shape[1]

        sin = self.sin[:seq_len].unsqueeze(0)
        cos = self.cos[:seq_len].unsqueeze(0)

        x_even = x[..., ::2]
        x_odd = x[..., 1::2]

        x_rotated = torch.stack(
            [
                x_even * cos - x_odd * sin,
                x_even * sin + x_odd * cos,
            ],
            dim=-1
        )

        return x_rotated.flatten(-2)
    
# ============================================================
# GATED ATTENTION POOLING
# ============================================================

class GatedAttentionPooling(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()

        self.attention_v = nn.Linear(embed_dim, embed_dim)
        self.attention_u = nn.Linear(embed_dim, embed_dim)

        self.attention_weights = nn.Linear(embed_dim, 1)

    def forward(self, x):
        """
        x: (B, T, C)
        """

        v = torch.tanh(self.attention_v(x))
        u = torch.sigmoid(self.attention_u(x))

        gated = v * u

        attn = self.attention_weights(gated)  # (B, T, 1)

        attn = torch.softmax(attn, dim=1)

        pooled = torch.sum(attn * x, dim=1)

        return pooled

# ============================================================
# LEARNABLE FREQUENCY COMPRESSION
# ============================================================

class FrequencyCompression(nn.Module):
    def __init__(self, channels):
        super().__init__()

        self.compress = nn.Sequential(

            # ------------------------------------------------
            # F -> F/2
            # ------------------------------------------------
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(3,1),
                stride=(2,1),
                padding=(1,0),
                groups=channels,
                bias=False
            ),

            # Pointwise fusion
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),
            nn.GELU(),

            # ------------------------------------------------
            # F/2 -> F/4
            # ------------------------------------------------
            nn.Conv2d(
                channels,
                channels,
                kernel_size=(3,1),
                stride=(2,1),
                padding=(1,0),
                groups=channels,
                bias=False
            ),

            # Pointwise fusion
            nn.Conv2d(
                channels,
                channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(channels),
            nn.GELU(),

            # Final reduction
            nn.AdaptiveAvgPool2d((1, None))
        )

    def forward(self, x):

        x = self.compress(x)

        return x.squeeze(2) # (B, C, T)
    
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

        self.branch1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.branch2 = nn.Conv2d(in_ch, out_ch, kernel_size=7, padding=3, bias=False)
        self.branch3 = nn.Sequential(
            # Depthwise dilated spatial conv
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size=3,
                padding=5,
                dilation=5,
                groups=in_ch,
                bias=False
            ),

            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),

            # Pointwise channel fusion
            nn.Conv2d(
                in_ch,
                out_ch,
                kernel_size=1,
                bias=False
            )
        )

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

        self.rope = RotaryPositionalEmbedding(embed_dim)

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

        self.pool = GatedAttentionPooling(embed_dim)

    def forward(self, x):
        # x: (B, C, T)

        x = x.permute(0, 2, 1)  # (B, T, C)

        # Apply RoPE
        x = self.rope(x)

        x = self.transformer(x)

        x = self.pool(x)  # (B, C)

        return x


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

        # Learnable frequency compression
        self.freq_compress = FrequencyCompression(config.embed_dim)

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

        # Compress frequency dimension
        x = self.freq_compress(x)  # (B, C, T)

        # Temporal modeling
        x = self.temporal_model(x)  # (B, C)

        return x
