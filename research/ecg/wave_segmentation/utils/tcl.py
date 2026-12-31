import torch


def build_tcl_views(x, crop_size, max_shift=200):
    """
    x: (B, 1, T)

    Returns:
        v1, v2: (B, 1, crop_size)
    """

    B, C, T = x.shape
    device = x.device

    # -------- sample anchor positions --------
    t = torch.randint(0, T - crop_size, (B,), device=device)

    # -------- sample temporal shifts --------
    shift = torch.randint(-max_shift, max_shift + 1, (B,), device=device)

    t2 = t + shift
    t2 = torch.clamp(t2, 0, T - crop_size)

    # -------- build index grids --------
    base = torch.arange(crop_size, device=device).unsqueeze(0)  # (1, W)

    idx1 = t.unsqueeze(1) + base  # (B, W)
    idx2 = t2.unsqueeze(1) + base

    idx1 = idx1.unsqueeze(1).expand(-1, C, -1)  # (B, C, W)
    idx2 = idx2.unsqueeze(1).expand(-1, C, -1)

    # -------- gather --------
    v1 = torch.gather(x, 2, idx1)
    v2 = torch.gather(x, 2, idx2)

    return v1, v2