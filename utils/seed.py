"""Random seed utilities for reproducibility."""

import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Set random seeds across all frameworks for reproducibility.

    Args:
        seed (int): The random seed value.
        deterministic (bool): If True, forces CUDA to use deterministic
            algorithms. Trades speed for reproducibility. Default: False.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
