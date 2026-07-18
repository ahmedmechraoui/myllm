"""Generic text-file dataset with sliding window.

Useful when you have a single large text file (or several concatenated)
and want to train a causal LM on it.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import torch
from torch.utils.data import Dataset

from ..tokenizer.base import Tokenizer
from .utils import clean_text


class TextDataset(Dataset):
    """Sliding-window token dataset over one or more text files.

    Args:
        tokenizer: A tokenizer instance (must support ``encode``).
        block_size: Context window length.
        paths: A path or list of paths to text files. If None, ``text`` is used.
        text: A raw string (used only if ``paths`` is None).
        stride: Step between consecutive windows. Defaults to ``block_size // 2``
            which gives ~2x overlap. Set equal to ``block_size`` for no overlap.
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        block_size: int,
        paths: Optional[Union[str, Path, List[Union[str, Path]]]] = None,
        text: Optional[str] = None,
        stride: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.stride = stride if stride is not None else max(1, block_size // 2)

        if paths is not None:
            if isinstance(paths, (str, Path)):
                paths = [paths]
            parts: List[str] = []
            for p in paths:
                parts.append(clean_text(Path(p).read_text(encoding="utf-8")))
            full = "\n\n".join(parts)
        elif text is not None:
            full = clean_text(text)
        else:
            raise ValueError("must pass either `paths` or `text`")

        self.token_ids: List[int] = tokenizer.encode(full)
        self.n_examples = max(0, (len(self.token_ids) - block_size - 1) // self.stride + 1)

    def __len__(self) -> int:
        return self.n_examples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = self.token_ids[start : start + self.block_size + 1]
        if len(chunk) < self.block_size + 1:
            # Pad with EOS if we ran off the end (rare with sliding stride).
            pad = self.tokenizer.eos_id
            chunk = chunk + [pad] * (self.block_size + 1 - len(chunk))
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

    def __repr__(self) -> str:
        return (
            f"TextDataset(block_size={self.block_size}, stride={self.stride}, "
            f"n_tokens={len(self.token_ids)}, n_examples={self.n_examples})"
        )
