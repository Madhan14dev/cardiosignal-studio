import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------
# Depthwise Separable Conv (unchanged core)
# --------------------------------------------------
class TimeChannelSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, apply_relu=True):
        super().__init__()

        padding = (kernel_size // 2) * dilation
        self.apply_relu = apply_relu

        self.depthwise = nn.Conv1d(
            in_ch, in_ch, kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_ch,
            bias=False
        )

        self.pointwise = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm1d(out_ch)

        if apply_relu:
            self.relu = nn.ReLU(inplace=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        if self.apply_relu:
            x = self.relu(x)
        return x


# --------------------------------------------------
# Improved SE (Temporal-aware)
# --------------------------------------------------
class TemporalSE(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()

        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, _ = x.shape

        avg = self.avg_pool(x).view(B, C)
        mx = self.max_pool(x).view(B, C)

        w = self.fc(avg + mx).view(B, C, 1)
        return x * w


# --------------------------------------------------
# Stochastic Depth
# --------------------------------------------------
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0], 1, 1)
        random_tensor = keep_prob + torch.rand(shape, device=x.device)
        binary_mask = torch.floor(random_tensor)
        return x / keep_prob * binary_mask


# --------------------------------------------------
# Multi-Scale Quartz Block (Improved)
# --------------------------------------------------
class QuartzBlock(nn.Module):
    def __init__(
        self,
        in_ch,
        out_ch,
        kernel_size,
        R=3,
        dilation=1,
        dropout=0.15,
        drop_path=0.1
    ):
        super().__init__()

        # -------------------------------
        # Multi-scale kernels
        # -------------------------------
        k_small = kernel_size
        k_large = kernel_size + 20  # widen receptive field

        self.branch1 = self._make_stack(in_ch, out_ch, k_small, R, dilation)
        self.branch2 = self._make_stack(in_ch, out_ch, k_large, R, dilation)

        self.merge = nn.Conv1d(out_ch * 2, out_ch, kernel_size=1, bias=False)
        self.merge_bn = nn.BatchNorm1d(out_ch)

        # -------------------------------
        # Residual
        # -------------------------------
        if in_ch == out_ch:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch)
            )

        # -------------------------------
        # Attention + regularization
        # -------------------------------
        self.se = TemporalSE(out_ch)
        self.drop_path = DropPath(drop_path)
        self.dropout = nn.Dropout(dropout)

        # Residual scaling (stability)
        self.alpha = nn.Parameter(torch.tensor(0.5))

        self.final_relu = nn.ReLU()

    def _make_stack(self, in_ch, out_ch, kernel, R, dilation):
        layers = []
        for i in range(R):
            is_last = (i == R - 1)
            layers.append(
                TimeChannelSeparableConv(
                    in_ch if i == 0 else out_ch,
                    out_ch,
                    kernel,
                    dilation=dilation,
                    apply_relu=not is_last
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        res = self.residual(x)

        # Multi-scale feature extraction
        x1 = self.branch1(x)
        x2 = self.branch2(x)

        x = torch.cat([x1, x2], dim=1)
        x = self.merge(x)
        x = self.merge_bn(x)

        # Residual with scaling + stochastic depth
        x = self.alpha * x
        x = self.drop_path(x)
        x = x + res

        # Attention + activation
        x = self.se(x)
        x = self.final_relu(x)
        x = self.dropout(x)

        return x