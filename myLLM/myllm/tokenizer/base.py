"""Abstract base class for tokenizers."""

from __future__ import annotations

import abc
from typing import Iterable, List, Sequence


class Tokenizer(abc.ABC):
    """Minimal tokenizer interface.

    Every tokenizer in this project implements:

    * ``encode(text)`` -> list of int ids
    * ``decode(ids)`` -> str
    * ``train(corpus, vocab_size)`` -> None (mutates self)
    * ``save(path)`` / ``load(path)`` -> persistence
    """

    pad_id: int = 0
    eos_id: int = 1
    bos_id: int = 2
    unk_id: int = 3

    @abc.abstractmethod
    def encode(self, text: str, add_special: bool = False) -> List[int]:
        """Encode ``text`` into a list of token ids."""
        ...

    @abc.abstractmethod
    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        """Decode a sequence of ids back to a string."""
        ...

    @abc.abstractmethod
    def train(self, corpus: Iterable[str], vocab_size: int) -> None:
        """Train the tokenizer on a corpus to reach ``vocab_size`` tokens."""
        ...

    @abc.abstractmethod
    def save(self, path: str) -> None:
        """Persist the tokenizer (vocab + merges) to ``path`` (a JSON file)."""
        ...

    @abc.abstractmethod
    def load(self, path: str) -> None:
        """Load the tokenizer from a file written by :meth:`save`."""
        ...

    # Convenience helpers ---------------------------------------------------

    @property
    @abc.abstractmethod
    def vocab_size(self) -> int:
        """Total vocabulary size (including special tokens)."""
        ...

    def encode_batch(self, texts: Iterable[str], add_special: bool = False) -> List[List[int]]:
        """Encode a batch of texts."""
        return [self.encode(t, add_special=add_special) for t in texts]

    def decode_batch(self, batches: Iterable[Sequence[int]], skip_special: bool = True) -> List[str]:
        """Decode a batch of id sequences."""
        return [self.decode(ids, skip_special=skip_special) for ids in batches]
