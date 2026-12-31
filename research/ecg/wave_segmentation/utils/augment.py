import torch


# =====================================================
# AUGMENTATION PIPELINE (GPU SAFE)
# =====================================================

def augment(x):
    """
    x: (B, 1, T) on GPU

    Returns:
        augmented x
    """

    B, C, T = x.shape
    device = x.device

    # =================================================
    # 1. GAUSSIAN NOISE
    # =================================================
    noise = 0.01 * torch.randn_like(x)
    x = x + noise

    # =================================================
    # 2. AMPLITUDE SCALING
    # =================================================
    scale = torch.rand(B, 1, 1, device=device) * 0.4 + 0.8  # [0.8, 1.2]
    x = x * scale

    # =================================================
    # 3. BASELINE SHIFT
    # =================================================
    shift = (torch.rand(B, 1, 1, device=device) - 0.5) * 0.1
    x = x + shift

    # =================================================
    # 4. VECTOR-BASED TIME MASKING
    # =================================================
    mask_ratio = 0.05
    mask_len = int(T * mask_ratio)

    if mask_len > 0:
        starts = torch.randint(0, T - mask_len, (B,), device=device)

        # create mask indices
        idx = (
            starts.unsqueeze(1)
            + torch.arange(mask_len, device=device).unsqueeze(0)
        )  # (B, mask_len)

        mask = torch.ones((B, 1, T), device=device)
        mask.scatter_(2, idx.unsqueeze(1), 0.0)

        x = x * mask

    return x