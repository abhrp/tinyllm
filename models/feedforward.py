"""Feed-forward network variants for the Transformer block.

Two implementations are provided:
- ``SwiGLU``: gated activation (Shazeer 2020) used in PaLM / Llama / Mistral.
- ``GELUFeedForward``: classic two-layer FFN with GELU, matching GPT-2.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _swiglu_hidden_dim(d_model: int, multiple_of: int = 64) -> int:
    """Compute the SwiGLU hidden dimension.

    Follows the Llama convention: 2/3 × 4 × d_model, rounded up to the
    nearest multiple of ``multiple_of`` for GEMM efficiency.

    Args:
        d_model (int): Model hidden dimension.
        multiple_of (int): Round result to this multiple. Default: 64.

    Returns:
        int: The hidden dimension for SwiGLU projections.
    """
    d_ff = int(2 / 3 * 4 * d_model)
    # Round up to nearest multiple_of
    d_ff = multiple_of * ((d_ff + multiple_of - 1) // multiple_of)
    return d_ff


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (Shazeer, 2020).

    Forward pass: ``output = W2( SiLU(W1(x)) ⊙ W3(x) )``

    Uses three bias-free linear projections.  Hidden dimension is computed
    via ``_swiglu_hidden_dim`` unless overridden.

    Args:
        d_model (int): Input/output dimension.
        d_ff (int | None): Hidden dimension. Auto-computed if None.
        multiple_of (int): Round d_ff to this multiple when auto-computing.
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        multiple_of: int = 64,
    ) -> None:
        super().__init__()
        if d_ff is None:
            d_ff = _swiglu_hidden_dim(d_model, multiple_of)

        self.d_ff = d_ff
        self.w1 = nn.Linear(d_model, d_ff, bias=False)  # gate input
        self.w2 = nn.Linear(d_ff, d_model, bias=False)  # output projection
        self.w3 = nn.Linear(d_model, d_ff, bias=False)  # value input

    def forward(self, x: Tensor) -> Tensor:
        """Apply SwiGLU transform.

        Args:
            x (Tensor): Shape ``(B, T, d_model)``.

        Returns:
            Tensor: Shape ``(B, T, d_model)``.
        """
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GELUFeedForward(nn.Module):
    """Classic two-layer feed-forward network with GELU activation (GPT-2).

    Forward pass: ``output = W2( GELU(W1(x)) )``

    Args:
        d_model (int): Input/output dimension.
        d_ff (int | None): Hidden dimension. Defaults to 4 × d_model.
    """

    def __init__(self, d_model: int, d_ff: int | None = None) -> None:
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model

        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """Apply GELU FFN transform.

        Args:
            x (Tensor): Shape ``(B, T, d_model)``.

        Returns:
            Tensor: Shape ``(B, T, d_model)``.
        """
        return self.w2(F.gelu(self.w1(x)))
