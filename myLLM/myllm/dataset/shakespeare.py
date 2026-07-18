"""Tiny Shakespeare dataset class.

The download helper lives in :mod:`myllm.dataset.utils` (which is
torch-free) so that data-preparation scripts can run without torch.
This module defines :class:`ShakespeareDataset`, which requires torch
because it subclasses ``torch.utils.data.Dataset``.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from ..tokenizer.base import Tokenizer
from .utils import clean_text, download_shakespeare, split_text

# Re-export for backward compatibility.
__all__ = ["ShakespeareDataset", "download_shakespeare"]


class ShakespeareDataset(Dataset):
    """Sliding-window token dataset over the tiny shakespeare text.

    Each ``__getitem__`` returns a ``(x, y)`` pair where ``x`` is a
    ``block_size`` token window and ``y`` is the same window shifted right
    by one (the standard next-token prediction target).
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        block_size: int,
        split: str = "train",
        data_dir: str | Path = "./data",
        val_frac: float = 0.05,
        token_ids: Optional[List[int]] = None,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test"}:
            raise ValueError(f"split must be train|val|test, got {split}")
        self.block_size = block_size
        self.split = split

        if token_ids is None:
            path = download_shakespeare(data_dir)
            text = clean_text(path.read_text(encoding="utf-8"))
            train, val, test = split_text(text, val_frac=val_frac)
            data = {"train": train, "val": val, "test": test}[split]
            self.token_ids = tokenizer.encode(data)
        else:
            self.token_ids = list(token_ids)

        # Each example starts at index i and spans [i, i+block_size+1).
        # So the number of examples is len - block_size - 1.
        self.n_examples = max(0, len(self.token_ids) - block_size - 1)

    def __len__(self) -> int:
        return self.n_examples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if idx < 0 or idx >= self.n_examples:
            raise IndexError(idx)
        chunk = self.token_ids[idx : idx + self.block_size + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

    def __repr__(self) -> str:
        return (
            f"ShakespeareDataset(split={self.split}, block_size={self.block_size}, "
            f"n_tokens={len(self.token_ids)}, n_examples={self.n_examples})"
        )
