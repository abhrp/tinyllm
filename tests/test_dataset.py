"""Tests for data/dataset.py — tokenization and DataLoader behaviour.

All tests use synthetic in-memory text to avoid network calls.
"""

import torch

from data.dataset import EOS_TOKEN_ID, TokenizedDataset, get_dataloader

# ---------------------------------------------------------------------------
# Shared fixture: a tiny synthetic corpus
# ---------------------------------------------------------------------------

_TEXTS = [
    "Hello world this is a test sentence for tokenization.",
    "Another document with different words to make the corpus longer.",
    "A third document so we have enough tokens to fill multiple windows.",
    "Keep adding documents until we have at least a few hundred tokens total.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Once upon a time in a land far away there lived a small dragon.",
]

SEQ_LEN = 16


def _make_dataset(seq_len: int = SEQ_LEN) -> TokenizedDataset:
    return TokenizedDataset(texts=_TEXTS, seq_len=seq_len, encoding_name="gpt2")


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_output_shapes() -> None:
    """Each sample must be a pair of tensors with shape (seq_len,)."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    assert len(ds) > 0, "Dataset must have at least one sample"
    input_ids, target_ids = ds[0]
    assert input_ids.shape == (SEQ_LEN,), f"input_ids shape {input_ids.shape}"
    assert target_ids.shape == (SEQ_LEN,), f"target_ids shape {target_ids.shape}"


def test_target_offset() -> None:
    """target_ids must equal input_ids shifted left by one position."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    input_ids, target_ids = ds[0]
    # The next-token relationship holds for all but the boundary position
    assert torch.all(target_ids[:-1] == input_ids[1:]), (
        "target_ids[i] must equal input_ids[i+1] for all interior positions"
    )


def test_consecutive_samples_are_contiguous() -> None:
    """Adjacent samples must share a boundary: sample[i][-1] == sample[i+1][0]."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    if len(ds) < 2:
        return  # Not enough data to test
    _, targets_0 = ds[0]
    inputs_1, _ = ds[1]
    assert targets_0[-1].item() == inputs_1[0].item(), (
        "Consecutive samples should be contiguous in the token stream"
    )


def test_dataloader_batch_shape() -> None:
    """DataLoader must yield tensors of shape (batch_size, seq_len)."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    batch_size = min(4, len(ds))
    loader = get_dataloader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    batch_inputs, batch_targets = next(iter(loader))
    assert batch_inputs.shape == (batch_size, SEQ_LEN)
    assert batch_targets.shape == (batch_size, SEQ_LEN)


def test_no_padding_tokens() -> None:
    """Concatenate-then-chunk strategy produces no padding (id 0) tokens."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    for i in range(min(len(ds), 10)):
        input_ids, _ = ds[i]
        assert 0 not in input_ids.tolist(), f"Unexpected pad token 0 in sample {i}"


def test_eos_separator_present() -> None:
    """EOS token (50256) must appear at least once across the corpus."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    found = any(
        EOS_TOKEN_ID in ds[i][0].tolist() or EOS_TOKEN_ID in ds[i][1].tolist()
        for i in range(len(ds))
    )
    assert found, f"EOS token {EOS_TOKEN_ID} not found anywhere in the tokenised corpus"


def test_dtype_is_long() -> None:
    """Returned tensors must be of dtype torch.long (int64) for embedding lookup."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    input_ids, target_ids = ds[0]
    assert input_ids.dtype == torch.long
    assert target_ids.dtype == torch.long


def test_dataset_len_consistent_with_tokens() -> None:
    """Number of samples must be (total_tokens - 1) // seq_len."""
    ds = _make_dataset(seq_len=SEQ_LEN)
    total_tokens = len(ds._tokens)
    expected_len = max(0, (total_tokens - 1) // SEQ_LEN)
    assert len(ds) == expected_len
