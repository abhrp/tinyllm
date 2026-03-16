"""Device selection and AMP context utilities."""

import contextlib
from contextlib import AbstractContextManager
from typing import Any

import torch


def get_device() -> torch.device:
    """Return the best available compute device.

    Priority order: CUDA > MPS > CPU.

    Returns:
        torch.device: The selected device.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_amp_context(
    device: torch.device,
    dtype_str: str = "bfloat16",
    enabled: bool = True,
) -> AbstractContextManager[Any]:
    """Return an appropriate autocast context manager for AMP.

    Supported combinations:
    - CUDA: bfloat16 or float16 → torch.autocast
    - CPU:  bfloat16 → torch.autocast; float16 → nullcontext
    - MPS:  autocast unsupported in torch < 2.4 → always nullcontext

    Args:
        device (torch.device): Target device.
        dtype_str (str): AMP dtype string — "bfloat16" or "float16".
        enabled (bool): If False, returns a null context (no AMP).

    Returns:
        AbstractContextManager: autocast or nullcontext.
    """
    if not enabled:
        return contextlib.nullcontext()

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16}
    if dtype_str not in dtype_map:
        raise ValueError(f"Unsupported amp_dtype '{dtype_str}'. Choose 'bfloat16' or 'float16'.")

    dtype = dtype_map[dtype_str]

    # MPS: autocast not supported until torch 2.4; fall back to no-op
    if device.type == "mps":
        return contextlib.nullcontext()

    # float16 on CPU is not well-supported; fall back to no-op
    if dtype == torch.float16 and device.type != "cuda":
        return contextlib.nullcontext()

    return torch.autocast(device_type=device.type, dtype=dtype)
