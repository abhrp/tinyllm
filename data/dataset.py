"""Dataset loading and tokenization for language model training.

Uses the "concatenate-then-chunk" strategy: all documents are tokenised and
concatenated into a single flat token array (separated by <|endoftext|>), then
sliced into fixed-length windows.  This avoids padding entirely and gives the
model full-length contexts at every step.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import tiktoken
import torch
from torch.utils.data import DataLoader, Dataset


EOS_TOKEN_ID: int = 50256  # <|endoftext|> in GPT-2 BPE


class TokenizedDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Flat-array language-model dataset built from a list of text documents.

    Documents are tokenised, joined with EOS separators, and stored as a
    contiguous ``numpy`` array.  Each call to ``__getitem__`` returns a
    ``(input_ids, target_ids)`` pair of shape ``(seq_len,)``.

    Args:
        texts (list[str]): Raw text documents.
        seq_len (int): Length of each training window (context size).
        encoding_name (str): tiktoken encoding name. Default: "gpt2".
    """

    def __init__(
        self,
        texts: list[str],
        seq_len: int,
        encoding_name: str = "gpt2",
    ) -> None:
        enc = tiktoken.get_encoding(encoding_name)

        # Tokenise all docs and concatenate with EOS separators
        all_ids: list[int] = []
        for text in texts:
            all_ids.extend(enc.encode(text))
            all_ids.append(EOS_TOKEN_ID)

        self._tokens = np.array(all_ids, dtype=np.int32)
        self._seq_len = seq_len

        # Number of complete (input, target) pairs we can produce
        # Each sample needs seq_len + 1 consecutive tokens (input[1:] = target)
        self._n_samples = max(0, (len(self._tokens) - 1) // seq_len)

    def __len__(self) -> int:
        return self._n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (input_ids, target_ids) windows of length seq_len.

        Args:
            idx (int): Sample index in ``[0, len(self))``.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                input_ids  — shape ``(seq_len,)``, dtype long
                target_ids — shape ``(seq_len,)``, dtype long; equals input_ids shifted by 1
        """
        start = idx * self._seq_len
        chunk = self._tokens[start : start + self._seq_len + 1]
        input_ids = torch.from_numpy(chunk[:-1].astype(np.int64))
        target_ids = torch.from_numpy(chunk[1:].astype(np.int64))
        return input_ids, target_ids


    @classmethod
    def from_tokens(
        cls,
        tokens: list[int],
        seq_len: int,
    ) -> "TokenizedDataset":
        """Construct a dataset directly from a pre-tokenised token list.

        Useful in tests to avoid network calls and control token IDs precisely.

        Args:
            tokens (list[int]): Flat sequence of token IDs.
            seq_len (int): Training window length.

        Returns:
            TokenizedDataset: Dataset backed by the provided token array.
        """
        instance = cls.__new__(cls)
        super(TokenizedDataset, instance).__init__()
        instance._tokens = np.array(tokens, dtype=np.int32)
        instance._seq_len = seq_len
        instance._n_samples = max(0, (len(instance._tokens) - 1) // seq_len)
        return instance


def build_dataset_from_hf(
    dataset_name: str,
    split: str,
    seq_len: int,
    encoding_name: str = "gpt2",
    streaming: bool = False,
    text_column: str = "text",
    max_samples: int | None = None,
) -> TokenizedDataset:
    """Build a ``TokenizedDataset`` from a Hugging Face dataset.

    Args:
        dataset_name (str): HF dataset identifier, e.g. "roneneldan/TinyStories".
        split (str): Dataset split, e.g. "train" or "validation".
        seq_len (int): Training context window length.
        encoding_name (str): tiktoken encoding name. Default: "gpt2".
        streaming (bool): Use streaming mode (memory-efficient for large datasets).
        text_column (str): Column name containing the text. Default: "text".
        max_samples (int | None): Cap the number of documents (useful for debugging).

    Returns:
        TokenizedDataset: Ready-to-use dataset.
    """
    from datasets import load_dataset  # type: ignore[import-untyped]

    ds: Any = load_dataset(dataset_name, split=split, streaming=streaming)

    texts: list[str] = []
    for i, sample in enumerate(ds):
        if max_samples is not None and i >= max_samples:
            break
        texts.append(sample[text_column])

    return TokenizedDataset(texts=texts, seq_len=seq_len, encoding_name=encoding_name)


def get_dataloader(
    dataset: TokenizedDataset,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> DataLoader[tuple[torch.Tensor, torch.Tensor]]:
    """Wrap a ``TokenizedDataset`` in a ``DataLoader``.

    Args:
        dataset (TokenizedDataset): The dataset to wrap.
        batch_size (int): Number of samples per batch.
        shuffle (bool): Shuffle samples each epoch. Default: True.
        num_workers (int): Number of worker processes. Default: 0.
        pin_memory (bool | None): Pin CPU memory for faster GPU transfer.
            Auto-detected from CUDA availability if None.

    Returns:
        DataLoader: Configured data loader yielding (input_ids, target_ids) batches
            of shape ``(batch_size, seq_len)``.
    """
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,  # Keep batch size constant throughout training
    )
