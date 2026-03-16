"""Tests for models/attention.py — RotaryEmbedding and MultiHeadAttention."""

import torch
import pytest

from models.attention import MultiHeadAttention, RotaryEmbedding, rotate_half

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

B, T, D_MODEL, N_HEADS = 2, 8, 64, 4
HEAD_DIM = D_MODEL // N_HEADS  # 16


# ---------------------------------------------------------------------------
# rotate_half
# ---------------------------------------------------------------------------


def test_rotate_half_shape() -> None:
    """rotate_half must preserve input shape."""
    x = torch.randn(B, N_HEADS, T, HEAD_DIM)
    out = rotate_half(x)
    assert out.shape == x.shape


def test_rotate_half_double_rotation_identity() -> None:
    """Applying rotate_half twice with negation should recover original.

    Mathematically, rotate_half(rotate_half(x)) == -x  (90° rotation twice = 180°).
    """
    x = torch.randn(4, 8)
    assert torch.allclose(rotate_half(rotate_half(x)), -x, atol=1e-6)


# ---------------------------------------------------------------------------
# RotaryEmbedding
# ---------------------------------------------------------------------------


def test_rope_output_shape() -> None:
    """RoPE must preserve tensor shape (B, n_heads, T, head_dim)."""
    rope = RotaryEmbedding(head_dim=HEAD_DIM, max_seq_len=64)
    x = torch.randn(B, N_HEADS, T, HEAD_DIM)
    out = rope(x)
    assert out.shape == x.shape


def test_rope_cos_sin_cache_shape() -> None:
    """Cos/sin caches must have shape (max_seq_len, head_dim)."""
    max_seq_len = 32
    rope = RotaryEmbedding(head_dim=HEAD_DIM, max_seq_len=max_seq_len)
    assert rope.cos_cache.shape == (max_seq_len, HEAD_DIM)
    assert rope.sin_cache.shape == (max_seq_len, HEAD_DIM)


def test_rope_position_zero_is_identity() -> None:
    """At position 0, cos=1 and sin=0, so RoPE is the identity."""
    rope = RotaryEmbedding(head_dim=HEAD_DIM, max_seq_len=64)
    x = torch.randn(1, 1, 1, HEAD_DIM)
    out = rope(x)
    # cos_cache[0] = all 1s, sin_cache[0] = all 0s → x * 1 + rotate_half(x) * 0 = x
    assert torch.allclose(out, x, atol=1e-6)


def test_rope_different_positions_differ() -> None:
    """Same input at different sequence positions should produce different outputs."""
    rope = RotaryEmbedding(head_dim=HEAD_DIM, max_seq_len=64)
    x = torch.ones(1, 1, 8, HEAD_DIM)
    out = rope(x)
    # Positions 1..7 should not all equal position 0
    assert not torch.allclose(out[:, :, 0, :], out[:, :, 4, :], atol=1e-4)


# ---------------------------------------------------------------------------
# MultiHeadAttention
# ---------------------------------------------------------------------------


def test_mha_output_shape() -> None:
    """MHA must map (B, T, d_model) → (B, T, d_model)."""
    mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS, max_seq_len=64)
    x = torch.randn(B, T, D_MODEL)
    out = mha(x)
    assert out.shape == (B, T, D_MODEL)


def test_mha_causal_mask() -> None:
    """Changing future tokens must NOT affect outputs at earlier positions.

    We run forward on two inputs that are identical up to T//2 but differ
    after that.  The outputs at [:, :T//2, :] must be identical.
    """
    mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS, max_seq_len=64)
    mha.eval()

    x = torch.randn(1, T, D_MODEL)
    x_modified = x.clone()
    x_modified[:, T // 2 :, :] += 100.0  # large perturbation in the future

    with torch.no_grad():
        out_orig = mha(x)
        out_mod = mha(x_modified)

    assert torch.allclose(out_orig[:, : T // 2, :], out_mod[:, : T // 2, :], atol=1e-5), (
        "Causal mask broken: future tokens leaked into past positions"
    )


def test_mha_batch_independence() -> None:
    """Different items in the same batch must not influence each other."""
    mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS, max_seq_len=64)
    mha.eval()

    x = torch.randn(2, T, D_MODEL)
    with torch.no_grad():
        out_batched = mha(x)
        out_single_0 = mha(x[:1])
        out_single_1 = mha(x[1:])

    assert torch.allclose(out_batched[:1], out_single_0, atol=1e-5)
    assert torch.allclose(out_batched[1:], out_single_1, atol=1e-5)


def test_mha_invalid_heads_raises() -> None:
    """Constructing MHA with non-divisible d_model/n_heads must raise AssertionError."""
    with pytest.raises(AssertionError):
        MultiHeadAttention(d_model=65, n_heads=4)


def test_mha_no_trainable_bias() -> None:
    """Q/K/V/out projections must have no bias (matching Llama convention)."""
    mha = MultiHeadAttention(d_model=D_MODEL, n_heads=N_HEADS)
    for proj_name in ("q_proj", "k_proj", "v_proj", "out_proj"):
        proj = getattr(mha, proj_name)
        assert proj.bias is None, f"{proj_name} should have bias=None"
