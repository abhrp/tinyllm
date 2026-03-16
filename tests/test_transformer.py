"""Tests for models/feedforward.py and models/transformer.py."""

import math

import torch
import pytest

from models.feedforward import GELUFeedForward, SwiGLU, _swiglu_hidden_dim
from models.transformer import GPT, GPTConfig, RMSNorm, TransformerBlock

# ---------------------------------------------------------------------------
# Tiny config for fast CPU tests
# ---------------------------------------------------------------------------

TINY = GPTConfig(
    vocab_size=256,
    d_model=64,
    n_heads=4,
    n_layers=2,
    max_seq_len=32,
    dropout=0.0,
    ffn_type="swiglu",
)
B, T = 2, 16


# ---------------------------------------------------------------------------
# SwiGLU / GELUFeedForward
# ---------------------------------------------------------------------------


def test_swiglu_output_shape() -> None:
    ffn = SwiGLU(d_model=64)
    x = torch.randn(B, T, 64)
    assert ffn(x).shape == (B, T, 64)


def test_swiglu_hidden_dim_multiple_of_64() -> None:
    for d in [64, 128, 256, 512]:
        d_ff = _swiglu_hidden_dim(d, multiple_of=64)
        assert d_ff % 64 == 0, f"d_ff={d_ff} not multiple of 64 for d_model={d}"


def test_swiglu_no_bias() -> None:
    ffn = SwiGLU(d_model=64)
    for name in ("w1", "w2", "w3"):
        assert getattr(ffn, name).bias is None, f"{name} should have no bias"


def test_gelu_ffn_output_shape() -> None:
    ffn = GELUFeedForward(d_model=64)
    x = torch.randn(B, T, 64)
    assert ffn(x).shape == (B, T, 64)


def test_gelu_ffn_default_hidden_dim() -> None:
    ffn = GELUFeedForward(d_model=64)
    assert ffn.w1.out_features == 4 * 64


# ---------------------------------------------------------------------------
# RMSNorm
# ---------------------------------------------------------------------------


def test_rmsnorm_output_shape() -> None:
    """RMSNorm must preserve input shape."""
    norm = RMSNorm(64)
    x = torch.randn(B, T, 64)
    assert norm(x).shape == (B, T, 64)


def test_rmsnorm_unit_rms() -> None:
    """With weight=1, output RMS should be ≈ 1 for each vector."""
    norm = RMSNorm(64)
    # weight is initialised to ones by default
    x = torch.randn(4, 64) * 5.0  # large variance input
    out = norm(x)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-4), (
        f"RMSNorm output RMS deviates from 1: {rms}"
    )


def test_rmsnorm_scales_with_weight() -> None:
    """Doubling the weight parameter should double the output magnitude."""
    norm = RMSNorm(64)
    x = torch.randn(4, 64)
    with torch.no_grad():
        out1 = norm(x).clone()
        norm.weight.fill_(2.0)
        out2 = norm(x)
    assert torch.allclose(out2, out1 * 2.0, atol=1e-5)


# ---------------------------------------------------------------------------
# TransformerBlock
# ---------------------------------------------------------------------------


def test_transformer_block_shape() -> None:
    """TransformerBlock must preserve (B, T, d_model)."""
    block = TransformerBlock(d_model=64, n_heads=4, max_seq_len=32)
    x = torch.randn(B, T, 64)
    assert block(x).shape == (B, T, 64)


def test_transformer_block_gelu_variant() -> None:
    """GELU variant must also preserve shape."""
    block = TransformerBlock(d_model=64, n_heads=4, max_seq_len=32, ffn_type="gelu")
    x = torch.randn(B, T, 64)
    assert block(x).shape == (B, T, 64)


# ---------------------------------------------------------------------------
# GPTConfig
# ---------------------------------------------------------------------------


def test_gptconfig_to_from_dict() -> None:
    """GPTConfig must survive a dict round-trip."""
    cfg = GPTConfig(vocab_size=512, d_model=128, n_heads=4, n_layers=2)
    d = cfg.to_dict()
    cfg2 = GPTConfig.from_dict(d)
    assert cfg == cfg2


def test_gptconfig_is_frozen() -> None:
    """GPTConfig must be immutable (frozen dataclass)."""
    cfg = GPTConfig()
    with pytest.raises((TypeError, AttributeError)):
        cfg.d_model = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# GPT
# ---------------------------------------------------------------------------


def test_gpt_forward_shape() -> None:
    """GPT.forward must return logits of shape (B, T, vocab_size)."""
    model = GPT(TINY)
    input_ids = torch.randint(0, TINY.vocab_size, (B, T))
    logits = model(input_ids)
    assert logits.shape == (B, T, TINY.vocab_size)


def test_gpt_weight_tying() -> None:
    """lm_head.weight must share storage with token_emb.weight."""
    model = GPT(TINY)
    assert model.lm_head.weight is model.token_emb.weight


def test_gpt_param_count() -> None:
    """Parameter count for a tiny model must match hand calculation.

    For TINY (vocab=256, d=64, h=4, L=2, swiglu):
    - token_emb: 256 * 64 = 16,384  (shared with lm_head → counted once)
    - Each TransformerBlock:
        RMSNorm1 + RMSNorm2: 2 * 64 = 128
        MHA (q/k/v/out, no bias): 4 * 64*64 = 16,384
        SwiGLU (w1/w2/w3, no bias): d_ff = _swiglu_hidden_dim(64) = 192
          w1: 64*192, w2: 192*64, w3: 64*192 → 3 * 64*192 = 36,864
        Block total: 128 + 16,384 + 36,864 = 53,376
    - 2 blocks: 106,752
    - final RMSNorm: 64
    - Total = 16,384 + 106,752 + 64 = 123,200
    """
    from models.feedforward import _swiglu_hidden_dim

    model = GPT(TINY)
    d = TINY.d_model  # 64
    v = TINY.vocab_size  # 256
    d_ff = _swiglu_hidden_dim(d)  # should be 192

    # Per-block params
    rmsnorm_params = 2 * d  # two norms, each has d params
    mha_params = 4 * d * d  # q/k/v/out, no bias
    ffn_params = 3 * d * d_ff  # w1/w2/w3
    block_params = rmsnorm_params + mha_params + ffn_params

    expected = (v * d) + (TINY.n_layers * block_params) + d  # emb + blocks + final norm
    actual = model.get_num_params()
    assert actual == expected, f"Expected {expected} params, got {actual}"


def test_gpt_autoregressive_consistency() -> None:
    """Logits at position 0 must not change when later tokens are perturbed."""
    model = GPT(TINY)
    model.eval()

    ids = torch.randint(0, TINY.vocab_size, (1, T))
    ids_mod = ids.clone()
    ids_mod[:, T // 2 :] = torch.randint(0, TINY.vocab_size, (1, T - T // 2))

    with torch.no_grad():
        logits_orig = model(ids)
        logits_mod = model(ids_mod)

    assert torch.allclose(logits_orig[:, : T // 2, :], logits_mod[:, : T // 2, :], atol=1e-5), (
        "Autoregressive consistency broken: future tokens affected earlier logits"
    )


def test_gpt_seq_len_limit_raises() -> None:
    """Passing a sequence longer than max_seq_len must raise AssertionError."""
    model = GPT(TINY)
    too_long = torch.randint(0, TINY.vocab_size, (1, TINY.max_seq_len + 1))
    with pytest.raises(AssertionError):
        model(too_long)
