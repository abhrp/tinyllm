"""Tests for evaluation/generate.py."""

from __future__ import annotations

import torch

from evaluation.generate import (
    _top_k_filter,
    _top_p_filter,
    generate,
    generate_text,
    greedy_generate,
)
from models.transformer import GPT, GPTConfig

# ---------------------------------------------------------------------------
# Tiny model for fast tests
# ---------------------------------------------------------------------------

TINY = GPTConfig(
    vocab_size=256,
    d_model=64,
    n_heads=4,
    n_layers=2,
    max_seq_len=32,
    dropout=0.0,
)
DEVICE = torch.device("cpu")

PROMPT_LEN = 4
MAX_NEW = 8


def _model() -> GPT:
    m = GPT(TINY)
    m.eval()
    return m


def _prompt() -> torch.Tensor:
    return torch.randint(0, TINY.vocab_size, (1, PROMPT_LEN))


# ---------------------------------------------------------------------------
# Sampling helper tests
# ---------------------------------------------------------------------------


def test_top_k_filter_keeps_k_values() -> None:
    """After top-k filtering, at most k logits are finite."""
    logits = torch.randn(100)
    filtered = _top_k_filter(logits, top_k=10)
    finite_count = filtered.isfinite().sum().item()
    assert finite_count == 10, f"Expected 10 finite logits, got {finite_count}"


def test_top_k_filter_zero_disables() -> None:
    """top_k=0 must leave logits unchanged."""
    logits = torch.randn(100)
    assert torch.equal(_top_k_filter(logits, top_k=0), logits)


def test_top_p_filter_nucleus_sums_to_one() -> None:
    """After top-p filtering, the kept probabilities must still sum to ≤ 1."""
    logits = torch.randn(1000)
    filtered = _top_p_filter(logits, top_p=0.9)
    probs = filtered[filtered.isfinite()].softmax(dim=0)
    assert probs.sum().item() <= 1.0 + 1e-5


def test_top_p_one_disables() -> None:
    """top_p=1.0 must not filter any logit."""
    logits = torch.randn(50)
    assert torch.equal(_top_p_filter(logits, top_p=1.0), logits)


# ---------------------------------------------------------------------------
# greedy_generate
# ---------------------------------------------------------------------------


def test_greedy_output_length() -> None:
    """Output must contain prompt + max_new_tokens tokens."""
    m = _model()
    prompt = _prompt()
    out = greedy_generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    assert out.shape == (1, PROMPT_LEN + MAX_NEW), f"Unexpected shape: {out.shape}"


def test_greedy_deterministic() -> None:
    """Two identical calls must produce identical outputs."""
    m = _model()
    prompt = _prompt()
    out1 = greedy_generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    out2 = greedy_generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    assert torch.equal(out1, out2), "greedy_generate is not deterministic"


def test_greedy_preserves_prompt() -> None:
    """The first PROMPT_LEN tokens of the output must equal the prompt."""
    m = _model()
    prompt = _prompt()
    out = greedy_generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    assert torch.equal(out[:, :PROMPT_LEN], prompt)


# ---------------------------------------------------------------------------
# generate (stochastic)
# ---------------------------------------------------------------------------


def test_generate_output_length() -> None:
    """Stochastic generate must also produce prompt + max_new_tokens tokens."""
    m = _model()
    prompt = _prompt()
    out = generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    assert out.shape == (1, PROMPT_LEN + MAX_NEW)


def test_generate_top_k1_is_deterministic() -> None:
    """top_k=1 must produce the same output as greedy (argmax)."""
    m = _model()
    prompt = _prompt()
    out_greedy = greedy_generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    out_topk1 = generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE, top_k=1)
    assert torch.equal(out_greedy, out_topk1), (
        "top_k=1 should match greedy output"
    )


def test_generate_tokens_in_vocab() -> None:
    """All generated tokens must be valid vocabulary IDs."""
    m = _model()
    prompt = _prompt()
    out = generate(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    assert out.min().item() >= 0
    assert out.max().item() < TINY.vocab_size


# ---------------------------------------------------------------------------
# generate_text
# ---------------------------------------------------------------------------


def test_generate_text_returns_list() -> None:
    """generate_text must return a Python list of ints."""
    m = _model()
    prompt = _prompt().squeeze(0)  # test 1D input handling
    result = generate_text(m, prompt, max_new_tokens=MAX_NEW, device=DEVICE)
    assert isinstance(result, list)
    assert all(isinstance(t, int) for t in result)
    assert len(result) == PROMPT_LEN + MAX_NEW
