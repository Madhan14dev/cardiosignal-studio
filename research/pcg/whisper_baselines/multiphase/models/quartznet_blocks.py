import torch
import torch.nn as nn

class TimeChannelSeparableConv(nn.Module):
    """
    Depthwise-separable convolution for efficient ECG processing.
    
    Architecture:
        Input -> Depthwise Conv -> Pointwise Conv -> BatchNorm -> [ReLU]
    
    FIXED: Added comprehensive documentation and optional ReLU application
    """
    def __init__(self, in_ch, out_ch, kernel_size, stride=1, dilation=1, apply_relu=True):
        super().__init__()

        padding = (kernel_size // 2) * dilation
        self.apply_relu = apply_relu

        # Depthwise: Per-channel filtering (1 filter per input channel)
        self.depthwise = nn.Conv1d(
            in_ch,
            in_ch,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_ch,  # Key: groups=in_channels makes this depthwise
            bias=False
        )

        # Pointwise: Cross-channel mixing (1x1 convolution)
        self.pointwise = nn.Conv1d(
            in_ch,
            out_ch,
            kernel_size=1,
            bias=False
        )

        # Batch normalization
        self.bn = nn.BatchNorm1d(out_ch)
        
        # Only instantiate ReLU if this specific layer needs it
        if self.apply_relu:
            self.relu = nn.ReLU(inplace=False)  # inplace=False for safety

    def forward(self, x):
        # Depthwise filtering
        x = self.depthwise(x)
        
        # Pointwise mixing
        x = self.pointwise(x)
        
        # Normalize
        x = self.bn(x)
        
        # Optional activation
        if self.apply_relu:
            x = self.relu(x)
            
        return x

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        B, C, _ = x.shape
        w = self.pool(x).view(B, C)
        w = self.fc(w).view(B, C, 1)
        return x * w
    
class QuartzBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size, R=3, dilation=1, dropout=0.1):
        super().__init__()

        layers = []
        for i in range(R):
            is_last = (i == R - 1)

            layers.append(
                TimeChannelSeparableConv(
                    in_ch if i == 0 else out_ch,
                    out_ch,
                    kernel_size,
                    dilation=dilation,
                    apply_relu=not is_last
                )
            )

        self.block = nn.Sequential(*layers)

        # Residual with normalization
        if in_ch == out_ch:
            self.residual = nn.BatchNorm1d(in_ch)
        else:
            self.residual = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_ch)
            )

        self.se = SEBlock(out_ch)
        self.dropout = nn.Dropout(dropout)
        self.final_relu = nn.ReLU()

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        res = self.residual(x)

        x = self.block(x)

        x = x + res          
        x = self.se(x)    
        x = self.final_relu(x)
        x = self.dropout(x)

        return x


# ============================================================================
# UNIT TESTS
# ============================================================================

if __name__ == "__main__":
    import torch
    
    print("="*70)
    print("Testing TimeChannelSeparableConv")
    print("="*70)
    
    # Test single separable conv
    conv = TimeChannelSeparableConv(
        in_ch=64,
        out_ch=128,
        kernel_size=33,
        apply_relu=True
    )
    
    x = torch.randn(4, 64, 100)  # (B, C, L)
    y = conv(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (4, 128, 100), f"Expected (4, 128, 100), got {y.shape}"
    print("TimeChannelSeparableConv test passed\n")
    
    print("="*70)
    print("Testing QuartzBlock")
    print("="*70)
    
    # Test block with channel expansion
    block = QuartzBlock(
        in_ch=64,
        out_ch=128,
        kernel_size=39,
        R=3
    )
    
    x = torch.randn(4, 64, 100)
    y = block(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (4, 128, 100), f"Expected (4, 128, 100), got {y.shape}"
    
    # Test that output is not all zeros (sign of collapse)
    assert y.abs().sum() > 0, "Output is all zeros - architecture may have exploded"
    print("QuartzBlock test passed\n")
    
    # Test block with channel identity
    print("="*70)
    print("Testing QuartzBlock (identity channels)")
    print("="*70)
    
    block_identity = QuartzBlock(
        in_ch=128,
        out_ch=128,
        kernel_size=51,
        R=3
    )
    
    x = torch.randn(4, 128, 100)
    y = block_identity(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (4, 128, 100), f"Expected (4, 128, 100), got {y.shape}"
    print("QuartzBlock identity test passed\n")
    
    # Verify gradient flow
    print("="*70)
    print("Testing gradient flow")
    print("="*70)
    
    x = torch.randn(2, 64, 100, requires_grad=True)
    block = QuartzBlock(64, 128, 39, R=3)
    y = block(x)
    loss = y.mean()
    loss.backward()
    
    assert x.grad is not None, "Gradients not flowing to input"
    assert x.grad.abs().sum() > 0, "Gradients are zero"
    print("Gradient flow test passed\n")
    
    print("="*70)
    print("All tests passed! ✓")
    print("="*70)
