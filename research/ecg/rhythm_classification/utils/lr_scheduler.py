import torch
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, SequentialLR

def create_scheduler_with_warmup(
    optimizer,
    warmup_steps: int,
    total_steps: int,
    lr_init: float = 1e-6,
    lr_max: float = 3e-4,
    eta_min: float = 1e-7
):
    """
    Optimal LARS-style scheduler for Phase 1 ECG Pretraining.
    Uses a Linear Warmup followed by a Cosine Decay to near-zero.
    """
    assert total_steps > warmup_steps, "total_steps must be > warmup_steps"

    # 1. Linear Warmup Lambda
    # Gradually increases the multiplier from 0.0 to 1.0 over the warmup period.
    def warmup_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        return 1.0

    warmup_scheduler = LambdaLR(optimizer, lr_lambda=warmup_lambda)

    # 2. Cosine Decay Scheduler
    # Handles the post-warmup phase where the model learns the bulk of features.
    cosine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=eta_min  # Decay to a very small value to keep training stable
    )

    # 3. Sequential Combination
    # Transitions precisely at the warmup_steps milestone.
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_steps]
    )

    return scheduler