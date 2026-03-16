"""Autoregressive text generation for GPT models.

Two strategies are provided:
- ``greedy_generate``: deterministic argmax decoding.
- ``generate``: stochastic sampling with temperature, top-k, and top-p (nucleus).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from models.transformer import GPT


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------


def _top_k_filter(logits: Tensor, top_k: int) -> Tensor:
    """Zero out all logits outside the top-k.

    Args:
        logits (Tensor): Shape ``(vocab_size,)`` or ``(B, vocab_size)``.
        top_k (int): Number of top logits to keep. If ≤ 0, returns unchanged.

    Returns:
        Tensor: Logits with non-top-k values set to ``-inf``.
    """
    if top_k <= 0:
        return logits
    top_k = min(top_k, logits.size(-1))
    threshold = logits.topk(top_k, dim=-1).values[..., -1, None]
    return logits.masked_fill(logits < threshold, float("-inf"))


def _top_p_filter(logits: Tensor, top_p: float) -> Tensor:
    """Zero out all logits outside the nucleus (cumulative probability ≥ top_p).

    Args:
        logits (Tensor): Shape ``(vocab_size,)`` or ``(B, vocab_size)``.
        top_p (float): Cumulative probability threshold. 1.0 means no filtering.

    Returns:
        Tensor: Logits with non-nucleus values set to ``-inf``.
    """
    if top_p >= 1.0:
        return logits

    sorted_logits, sorted_indices = logits.sort(dim=-1, descending=True)
    cumulative_probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)

    # Remove tokens once cumulative probability exceeds top_p
    # Shift right by one so the token that crosses the threshold is kept
    remove_mask = cumulative_probs - sorted_logits.softmax(dim=-1) > top_p
    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))

    # Scatter back to original ordering
    result = torch.zeros_like(logits)
    result.scatter_(-1, sorted_indices, sorted_logits)
    return result


# ---------------------------------------------------------------------------
# Public generation functions
# ---------------------------------------------------------------------------


@torch.no_grad()
def greedy_generate(
    model: GPT,
    input_ids: Tensor,
    max_new_tokens: int,
    device: torch.device,
) -> Tensor:
    """Deterministic greedy decoding (argmax at each step).

    Args:
        model (GPT): A trained GPT model.
        input_ids (Tensor): Prompt token IDs of shape ``(1, T)``.
        max_new_tokens (int): Number of new tokens to generate.
        device (torch.device): Device for the computation.

    Returns:
        Tensor: Generated token IDs of shape ``(1, T + max_new_tokens)``.
    """
    model.eval()
    ids = input_ids.to(device)
    max_seq = model.config.max_seq_len

    for _ in range(max_new_tokens):
        # Truncate context to max_seq_len
        context = ids[:, -max_seq:]
        logits = model(context)          # (1, T, vocab_size)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # (1, 1)
        ids = torch.cat([ids, next_token], dim=1)

    return ids


@torch.no_grad()
def generate(
    model: GPT,
    input_ids: Tensor,
    max_new_tokens: int,
    device: torch.device,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.95,
) -> Tensor:
    """Stochastic autoregressive text generation.

    Applies temperature scaling → top-k filtering → top-p (nucleus) filtering,
    then samples from the resulting distribution.

    Set ``temperature`` close to 0 for near-greedy behaviour;
    set ``top_k=1`` for fully deterministic output.

    Args:
        model (GPT): A trained GPT model.
        input_ids (Tensor): Prompt token IDs of shape ``(1, T)``.
        max_new_tokens (int): Number of new tokens to generate.
        device (torch.device): Device for the computation.
        temperature (float): Softmax temperature. Default: 1.0.
        top_k (int): Keep only the top-k logits. 0 disables. Default: 50.
        top_p (float): Nucleus sampling threshold. 1.0 disables. Default: 0.95.

    Returns:
        Tensor: Token IDs of shape ``(1, T + max_new_tokens)``.
    """
    model.eval()
    ids = input_ids.to(device)
    max_seq = model.config.max_seq_len

    for _ in range(max_new_tokens):
        context = ids[:, -max_seq:]
        logits = model(context)[:, -1, :]  # (1, vocab_size)

        # Temperature scaling (clamp to avoid division by zero)
        logits = logits / max(temperature, 1e-8)

        # Top-k then top-p filtering
        logits = _top_k_filter(logits, top_k)
        logits = _top_p_filter(logits, top_p)

        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)  # (1, 1)
        ids = torch.cat([ids, next_token], dim=1)

    return ids


def generate_text(
    model: GPT,
    prompt_ids: Tensor,
    max_new_tokens: int,
    device: torch.device,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 0.95,
) -> list[int]:
    """Wrapper that returns generated token IDs as a plain Python list.

    Args:
        model (GPT): A trained GPT model.
        prompt_ids (Tensor): Prompt token IDs of shape ``(1, T)`` or ``(T,)``.
        max_new_tokens (int): Number of new tokens to generate.
        device (torch.device): Device for the computation.
        temperature (float): Sampling temperature. Default: 1.0.
        top_k (int): Top-k filtering. Default: 50.
        top_p (float): Nucleus sampling threshold. Default: 0.95.

    Returns:
        list[int]: All token IDs (prompt + generated).
    """
    if prompt_ids.dim() == 1:
        prompt_ids = prompt_ids.unsqueeze(0)
    out = generate(model, prompt_ids, max_new_tokens, device, temperature, top_k, top_p)
    return out[0].tolist()
