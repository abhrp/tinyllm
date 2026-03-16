"""Multi-head causal self-attention with Rotary Position Embeddings (RoPE).

Reference:
    Su et al., "RoFormer: Enhanced Transformer with Rotary Position Embedding"
    https://arxiv.org/abs/2104.09864
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def rotate_half(x: Tensor) -> Tensor:
    """Rotate the second half of the last dimension into the first half.

    Used to apply the RoPE rotation: x_rot = x * cos + rotate_half(x) * sin

    Args:
        x (Tensor): Input tensor of shape ``(..., head_dim)``.
            ``head_dim`` must be even.

    Returns:
        Tensor: Shape ``(..., head_dim)`` — ``[-x[..., half:], x[..., :half]]``.
    """
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


class RotaryEmbedding(nn.Module):
    """Pre-computed sinusoidal position embeddings for RoPE.

    Caches ``cos`` and ``sin`` tables up to ``max_seq_len`` as non-trainable
    buffers so they move with the model to the correct device.

    Args:
        head_dim (int): Dimension of each attention head.  Must be even.
        max_seq_len (int): Maximum sequence length to pre-compute.
        base (int): RoPE frequency base. Default: 10000.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        base: int = 10000,
    ) -> None:
        super().__init__()
        assert head_dim % 2 == 0, f"head_dim must be even, got {head_dim}"

        # θ_i = 1 / base^(2i / head_dim)  for i in [0, head_dim/2)
        half = head_dim // 2
        theta = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(positions, theta)  # (max_seq_len, half)

        # Expand to full head_dim by duplicating: [cos, cos], [sin, sin]
        cos_cache = torch.cat([angles.cos(), angles.cos()], dim=-1)  # (T, head_dim)
        sin_cache = torch.cat([angles.sin(), angles.sin()], dim=-1)  # (T, head_dim)

        self.register_buffer("cos_cache", cos_cache, persistent=False)
        self.register_buffer("sin_cache", sin_cache, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """Apply RoPE rotations to query or key tensors.

        Args:
            x (Tensor): Shape ``(B, n_heads, T, head_dim)``.

        Returns:
            Tensor: Same shape — positions encoded via rotation.
        """
        seq_len = x.shape[2]
        cos = self.cos_cache[:seq_len].unsqueeze(0).unsqueeze(0)  # (1, 1, T, head_dim)
        sin = self.sin_cache[:seq_len].unsqueeze(0).unsqueeze(0)
        return x * cos + rotate_half(x) * sin


class MultiHeadAttention(nn.Module):
    """Causal multi-head self-attention using SDPA with RoPE.

    Uses ``torch.nn.functional.scaled_dot_product_attention`` with
    ``is_causal=True`` — no explicit mask materialisation required.

    Args:
        d_model (int): Model hidden dimension.
        n_heads (int): Number of attention heads.  ``d_model`` must be
            divisible by ``n_heads``.
        dropout (float): Attention dropout probability. Default: 0.0.
        max_seq_len (int): Maximum context length for RoPE cache. Default: 2048.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0, (
            f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        )

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.attn_dropout = dropout

        # No bias in Q/K/V projections (modern convention, matches Llama)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.rotary_emb = RotaryEmbedding(self.head_dim, max_seq_len)

    def forward(self, x: Tensor) -> Tensor:
        """Compute causal multi-head self-attention.

        Args:
            x (Tensor): Input of shape ``(B, T, d_model)``.

        Returns:
            Tensor: Output of shape ``(B, T, d_model)``.
        """
        B, T, _ = x.shape

        # Project and reshape: (B, T, d_model) → (B, n_heads, T, head_dim)
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE to queries and keys
        q = self.rotary_emb(q)
        k = self.rotary_emb(k)

        # Scaled dot-product attention (Flash Attention kernel if available)
        dropout_p = self.attn_dropout if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=dropout_p,
            is_causal=True,
        )  # (B, n_heads, T, head_dim)

        # Merge heads and project back: (B, T, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.out_proj(attn_out)
