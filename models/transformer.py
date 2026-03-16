"""Full GPT-style decoder-only Transformer.

Components:
- ``RMSNorm``: Root Mean Square normalisation (Zhang & Sennrich, 2019).
- ``TransformerBlock``: Pre-LN decoder block with MHA + FFN.
- ``GPTConfig``: Frozen hyperparameter dataclass.
- ``GPT``: Full model with token embeddings, blocks, and language-model head.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.nn as nn
from torch import Tensor

from models.attention import MultiHeadAttention
from models.feedforward import GELUFeedForward, SwiGLU


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalisation (no mean subtraction, no bias).

    Faster than LayerNorm and equivalent in quality (Llama, Mistral).
    Normalises by ``x / sqrt( mean(x²) + ε ) * weight``.

    Args:
        d_model (int): Feature dimension to normalise.
        eps (float): Numerical stability epsilon. Default: 1e-5.
    """

    def __init__(self, d_model: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        """Apply RMSNorm.

        Args:
            x (Tensor): Shape ``(*, d_model)``.

        Returns:
            Tensor: Same shape as input.
        """
        rms = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return (x.float() / rms * self.weight).to(x.dtype)


class TransformerBlock(nn.Module):
    """Pre-LN decoder-only Transformer block.

    Applies:
        1. RMSNorm → MultiHeadAttention → residual
        2. RMSNorm → FeedForward → residual

    Args:
        d_model (int): Hidden dimension.
        n_heads (int): Number of attention heads.
        d_ff (int | None): FFN hidden dimension. Auto-computed if None.
        dropout (float): Dropout probability. Default: 0.0.
        max_seq_len (int): Maximum context length for RoPE. Default: 2048.
        ffn_type (str): "swiglu" or "gelu". Default: "swiglu".
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int | None = None,
        dropout: float = 0.0,
        max_seq_len: int = 2048,
        ffn_type: Literal["swiglu", "gelu"] = "swiglu",
    ) -> None:
        super().__init__()
        self.rms_norm1 = RMSNorm(d_model)
        self.rms_norm2 = RMSNorm(d_model)
        self.attn = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
        if ffn_type == "swiglu":
            self.ffn: nn.Module = SwiGLU(d_model=d_model, d_ff=d_ff)
        else:
            self.ffn = GELUFeedForward(d_model=d_model, d_ff=d_ff)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the Transformer block.

        Args:
            x (Tensor): Shape ``(B, T, d_model)``.

        Returns:
            Tensor: Shape ``(B, T, d_model)``.
        """
        x = x + self.attn(self.rms_norm1(x))
        x = x + self.ffn(self.rms_norm2(x))
        return x


@dataclass(frozen=True)
class GPTConfig:
    """Frozen hyperparameter configuration for the GPT model.

    Attributes:
        vocab_size (int): Vocabulary size.
        d_model (int): Hidden/embedding dimension.
        n_heads (int): Number of attention heads.
        n_layers (int): Number of TransformerBlocks.
        max_seq_len (int): Maximum context window length.
        dropout (float): Dropout probability.
        ffn_type (str): FFN variant — "swiglu" or "gelu".
    """

    vocab_size: int = 50257
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    max_seq_len: int = 512
    dropout: float = 0.1
    ffn_type: Literal["swiglu", "gelu"] = "swiglu"

    def to_dict(self) -> dict[str, Any]:
        """Serialise config to a plain dict (for checkpoint metadata)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> GPTConfig:
        """Deserialise config from a plain dict."""
        return cls(**d)


class GPT(nn.Module):
    """Decoder-only GPT language model.

    Architecture:
        token_emb → dropout → N × TransformerBlock → RMSNorm → lm_head

    Weight tying: ``lm_head.weight`` shares parameters with ``token_emb.weight``.

    Weight initialisation follows GPT-2:
        - Linear / Embedding: ``Normal(0, 0.02)``
        - Residual projections (``out_proj``, ``w2``): scaled by
          ``1 / sqrt(2 × n_layers)`` to prevent residual stream variance growth.

    Args:
        config (GPTConfig): Model hyperparameters.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                dropout=config.dropout,
                max_seq_len=config.max_seq_len,
                ffn_type=config.ffn_type,
            )
            for _ in range(config.n_layers)
        ])
        self.rms_norm_final = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding and lm_head weights (GPT-2 standard)
        # Must happen BEFORE torch.compile()
        self.lm_head.weight = self.token_emb.weight

        # Initialise weights
        self.apply(self._init_weights)
        # Re-apply scaled init to residual projections
        self._init_residual_projections()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """Apply GPT-2–style weight initialisation."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _init_residual_projections(self) -> None:
        """Scale residual projection weights by 1/sqrt(2 * n_layers).

        This prevents the variance of the residual stream from growing
        with depth — a GPT-2 trick also used in Llama.
        """
        scale = 1.0 / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.out_proj.weight, mean=0.0, std=0.02 * scale)
            if isinstance(block.ffn, SwiGLU):
                nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=0.02 * scale)
            elif isinstance(block.ffn, GELUFeedForward):
                nn.init.normal_(block.ffn.w2.weight, mean=0.0, std=0.02 * scale)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, input_ids: Tensor) -> Tensor:
        """Compute next-token logits for all positions.

        Args:
            input_ids (Tensor): Token indices of shape ``(B, T)``, dtype long.
                ``T`` must not exceed ``config.max_seq_len``.

        Returns:
            Tensor: Logits of shape ``(B, T, vocab_size)``.
        """
        _, T = input_ids.shape
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"
        )

        x = self.dropout(self.token_emb(input_ids))  # (B, T, d_model)
        for block in self.blocks:
            x = block(x)
        x = self.rms_norm_final(x)
        return self.lm_head(x)  # (B, T, vocab_size)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def get_num_params(self, count_embeddings: bool = True) -> int:
        """Count trainable parameters.

        Args:
            count_embeddings (bool): Include embedding parameters. Because
                lm_head shares weights with token_emb, they are counted once.

        Returns:
            int: Total trainable parameter count.
        """
        # lm_head.weight is tied to token_emb.weight — avoid double-counting
        params = {p.data_ptr(): p for p in self.parameters() if p.requires_grad}
        total = sum(p.numel() for p in params.values())
        if not count_embeddings:
            total -= self.token_emb.weight.numel()
        return total
