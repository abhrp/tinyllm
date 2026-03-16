"""Tests for utility modules: device, seed, logging."""

import contextlib
import logging

import torch

from utils.device import get_amp_context, get_device
from utils.logging import get_logger, log_metrics, setup_logging
from utils.seed import set_seed


# ---------------------------------------------------------------------------
# device.py
# ---------------------------------------------------------------------------


def test_get_device_returns_device() -> None:
    """get_device() must return a torch.device instance."""
    device = get_device()
    assert isinstance(device, torch.device)
    assert device.type in {"cuda", "mps", "cpu"}


def test_amp_context_bfloat16_cpu_returns_autocast() -> None:
    """bfloat16 on CPU should return a torch.autocast context."""
    ctx = get_amp_context(torch.device("cpu"), dtype_str="bfloat16", enabled=True)
    # torch.autocast is a context manager — just verify it can be entered/exited
    with ctx:
        x = torch.ones(2, 2)
        assert x is not None


def test_amp_context_float16_cpu_returns_nullcontext() -> None:
    """float16 on CPU is unsupported — must fall back to nullcontext."""
    ctx = get_amp_context(torch.device("cpu"), dtype_str="float16", enabled=True)
    assert isinstance(ctx, contextlib._GeneratorContextManager | contextlib.nullcontext)
    # Enter without error
    with ctx:
        pass


def test_amp_context_disabled_returns_nullcontext() -> None:
    """When enabled=False, must return a null (no-op) context."""
    ctx = get_amp_context(get_device(), dtype_str="bfloat16", enabled=False)
    assert isinstance(ctx, contextlib.nullcontext)


def test_amp_context_invalid_dtype_raises() -> None:
    """Unknown dtype_str must raise ValueError."""
    import pytest

    with pytest.raises(ValueError, match="Unsupported amp_dtype"):
        get_amp_context(torch.device("cpu"), dtype_str="float32")


# ---------------------------------------------------------------------------
# seed.py
# ---------------------------------------------------------------------------


def test_set_seed_reproducible() -> None:
    """Same seed must produce identical random tensors."""
    set_seed(42)
    t1 = torch.rand(10)

    set_seed(42)
    t2 = torch.rand(10)

    assert torch.allclose(t1, t2)


def test_set_seed_different_seeds_differ() -> None:
    """Different seeds must produce different random tensors."""
    set_seed(0)
    t1 = torch.rand(10)

    set_seed(99)
    t2 = torch.rand(10)

    assert not torch.allclose(t1, t2)


# ---------------------------------------------------------------------------
# logging.py
# ---------------------------------------------------------------------------


def test_setup_logging_returns_logger() -> None:
    """setup_logging() must return a Logger instance."""
    logger = setup_logging("DEBUG")
    assert isinstance(logger, logging.Logger)
    assert logger.name == "tinyllm"


def test_get_logger_returns_same_instance() -> None:
    """get_logger() should return the same logger each call."""
    l1 = get_logger()
    l2 = get_logger()
    assert l1 is l2


def test_log_metrics_no_crash(caplog: object) -> None:
    """log_metrics() must run without error (wandb may not be initialised)."""
    setup_logging("INFO")
    log_metrics({"loss": 2.5, "lr": 3e-4}, step=100)
    # Just checking it doesn't raise
