"""Learning rate schedulers for Transformer training."""

from __future__ import annotations

import math

import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR


def get_cosine_schedule_with_warmup(
    optimizer: optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
    peak_lr: float,
    min_lr: float,
) -> LambdaLR:
    """Cosine decay schedule with linear warmup (Chinchilla convention).

    Three phases:
        1. **Warmup** (0 ≤ step < warmup_steps): LR increases linearly
           from 0 → peak_lr.
        2. **Cosine decay** (warmup_steps ≤ step ≤ max_steps): LR decreases
           from peak_lr → min_lr following a cosine curve.
        3. **Constant** (step > max_steps): LR stays at min_lr.

    Args:
        optimizer (Optimizer): The optimizer whose LR to schedule.
        warmup_steps (int): Number of linear warmup steps.
        max_steps (int): Total training steps (end of cosine decay).
        peak_lr (float): Maximum learning rate (set on the optimizer).
        min_lr (float): Minimum learning rate after decay. Chinchilla
            recommends ``min_lr = 0.1 × peak_lr``.

    Returns:
        LambdaLR: Scheduler that multiplies the base LR by the computed factor.
    """
    lr_ratio = min_lr / peak_lr  # fraction of peak_lr at the floor

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            # Linear warmup: 0 → 1.0
            return step / max(1, warmup_steps)
        if step > max_steps:
            # Constant floor
            return lr_ratio
        # Cosine decay: peak (1.0) → floor (lr_ratio)
        decay_steps = max_steps - warmup_steps
        elapsed = step - warmup_steps
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * elapsed / decay_steps))
        return lr_ratio + (1.0 - lr_ratio) * cosine_factor

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
