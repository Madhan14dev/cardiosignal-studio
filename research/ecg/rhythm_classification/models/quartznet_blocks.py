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


class QuartzBlock(nn.Module):
    """
    QuartzNet residual block with R repetitions of separable convolutions.
    
    Architecture:
        ┌─────────────────────────────────────────────┐
        │  Input (x)                                  │
        │                                             │
        │  ┌─ [R repeated separable convs] ──┐       │
        │  │  (ReLU off on last layer)       │       │
        │  └──────────────────────────────────┤       │
        │         |                           │       │
        │         └─ [Residual Transform] ───┤       │
        │                                     ▼       │
        │                                  [Add]      │
        │                                     |       │
        │                                  [ReLU]    │
        │                                     |       │
        │  Output (y)                        ▼       │
        └─────────────────────────────────────────────┘
    
    KEY DESIGN DECISION: POST-ACTIVATION
    - ReLU is applied AFTER the residual addition
    - This is the "pre-activation" style of ResNet
    - Allows gradient flow: identity path is linear through the block
    - Prevents premature activation squashing when combining pathways
    
    FIXED: Added detailed documentation of the architecture
    """
    def __init__(self, in_ch, out_ch, kernel_size, R=3):
        super().__init__()

        layers = []
        for i in range(R):
            # For all but the last layer: apply ReLU immediately after BatchNorm
            # For the last layer: skip ReLU (save computation, let final activation happen after add)
            is_last_layer = (i == R - 1)
            
            layers.append(
                TimeChannelSeparableConv(
                    in_ch if i == 0 else out_ch,  # First layer: in_ch; rest: out_ch
                    out_ch,
                    kernel_size,
                    apply_relu=not is_last_layer  # Turn OFF ReLU for the last layer!
                )
            )

        self.block = nn.Sequential(*layers)

        # Residual path: project input channels to output channels if needed
        # Identity if channels match, Conv1x1 otherwise
        self.residual = nn.Conv1d(in_ch, out_ch, kernel_size=1) \
            if in_ch != out_ch else nn.Identity()
            
        # The final activation belongs here, to be applied AFTER the addition
        # This is critical for gradient flow and residual learning
        self.final_relu = nn.ReLU(inplace=False)

    def forward(self, x):
        """
        Forward pass with proper residual connection.
        
        Args:
            x: Input tensor (B, in_ch, L)
        
        Returns:
            Output tensor (B, out_ch, L)
        """
        # Prepare residual path
        res = self.residual(x)  # (B, out_ch, L)
        
        # Pass through stacked separable convolutions
        # Output is pre-activation (can be negative values)
        x = self.block(x)  # (B, out_ch, L)
        
        # Add residual connection
        x = x + res  # (B, out_ch, L)
        
        # Apply final activation after addition
        # This is crucial: signals flow through sum before hitting saturation
        return self.final_relu(x)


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
    print("✓ TimeChannelSeparableConv test passed\n")
    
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
    print("✓ QuartzBlock test passed\n")
    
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
    print("✓ QuartzBlock identity test passed\n")
    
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
    print("✓ Gradient flow test passed\n")
    
    print("="*70)
    print("All tests passed! ✓")
    print("="*70)
