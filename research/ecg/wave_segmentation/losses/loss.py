import torch
import torch.nn.functional as F


def info_nce_loss(z1, z2, temperature=0.1):
    """
    Stable InfoNCE using cross-entropy formulation

    Args:
        z1, z2: (B, D) normalized embeddings

    Returns:
        scalar loss
    """

    assert z1.shape == z2.shape
    B = z1.size(0)

    # -------- Normalize --------
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    # -------- Concatenate --------
    z = torch.cat([z1, z2], dim=0)   # (2B, D)

    # -------- Similarity matrix --------
    sim = torch.mm(z, z.T)           # (2B, 2B)
    sim = sim / temperature

    # -------- Mask self-similarity --------
    mask = torch.eye(2 * B, device=z.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, float('-inf'))

    # -------- Targets --------
    targets = torch.arange(2 * B, device=z.device)
    targets = (targets + B) % (2 * B)

    # -------- Cross-entropy loss --------
    loss = F.cross_entropy(sim, targets)

    return loss