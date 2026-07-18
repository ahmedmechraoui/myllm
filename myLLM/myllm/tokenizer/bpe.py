"""Byte-level Byte-Pair-Encoding (BPE) tokenizer.

This is a from-scratch implementation inspired by GPT-2's tokenizer.
It uses ``regex`` (the third-party module) for GPT-2 style pre-tokenization
because the pattern relies on lookbehind assertions that the stdlib ``re``
module does not support.

Algorithm (high level):

1.  **Pre-tokenize** the raw text using the GPT-2 pattern. Each match becomes
    a "word" that will be BPE'd independently.
2.  **Byte-map** each pre-token to its UTF-8 byte sequence, then to the
    printable unicode range via ``bytes_to_unicode`` (the standard GPT-2
    trick that avoids whitespace/control characters in the vocab).
3.  **Learn merges**: repeatedly find the most frequent adjacent pair of
    symbols across all pre-tokens and merge them, until ``vocab_size`` is
    reached or no more pairs.
4.  **Encode** a new text by re-running pre-tok + byte-map, then greedily
    applying the learned merges in priority order.

This module also supports **special tokens** (``<pad>``, ``<eos>`` etc.),
which are reserved ids at the start of the vocab and never split by BPE.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import regex as re

from .base import Tokenizer
from .special_tokens import SPECIAL_TOKENS, special_token_list


# GPT-2 pre-tokenization regex. Splits text into chunks that should not
# be merged across (e.g. contractions stay together, but spaces form
# their own chunks that get glued to the following word during BPE).
PAT = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def bytes_to_unicode() -> Dict[int, str]:
    """Reversible mapping from bytes to printable unicode characters.

    This is the standard GPT-2 trick: every byte (0..255) is mapped to a
    single unicode codepoint. The first 33 control bytes plus the 127..160
    range are remapped to avoid whitespace/control characters.
    """
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def get_pairs(word: Sequence[str]) -> List[Tuple[str, str]]:
    """Return all adjacent symbol pairs in ``word``."""
    return list(zip(word[:-1], word[1:]))


class BPETokenizer(Tokenizer):
    """Byte-level BPE tokenizer with special tokens.

    Attributes:
        vocab: dict ``token_str -> id``.
        merges: list of ``(a, b)`` pairs, in learned priority order.
        byte_encoder: cached ``bytes_to_unicode`` dict.
        special: dict ``name -> token_str`` of reserved special tokens.
    """

    def __init__(
        self,
        vocab: Optional[Dict[str, int]] = None,
        merges: Optional[List[Tuple[str, str]]] = None,
        special: Optional[Dict[str, str]] = None,
    ) -> None:
        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}

        # Default to the special-token set, which occupy the first ids.
        self.special = special if special is not None else dict(SPECIAL_TOKENS)
        self.special_inv = {v: k for k, v in self.special.items()}

        if vocab is not None and merges is not None:
            self.vocab = vocab
            self.merges = merges
        else:
            # Seed a minimal vocab: special tokens + the 256 byte tokens.
            self.vocab, self.merges = self._seed_vocab()

        # Build a rank map for fast encoding: pair -> priority.
        self._build_merge_ranks()

        # Set well-known ids.
        self.pad_id = self.vocab.get(self.special["pad"], 0)
        self.eos_id = self.vocab.get(self.special["eos"], 1)
        self.bos_id = self.vocab.get(self.special["bos"], 2)
        self.unk_id = self.vocab.get(self.special["unk"], 3)

        # Pre-compile the special-token regex for splitting during encode.
        self._special_re = re.compile(
            "|".join(re.escape(t) for t in self.special.values())
        )

    # ---------------------------------------------------------------------
    # Setup helpers
    # ---------------------------------------------------------------------

    def _seed_vocab(self) -> Tuple[Dict[str, int], List[Tuple[str, str]]]:
        """Build the initial vocab: special tokens first, then 256 byte tokens."""
        vocab: Dict[str, int] = {}
        for tok in self.special.values():
            if tok not in vocab:
                vocab[tok] = len(vocab)
        for b in sorted(self.byte_encoder.values()):
            if b not in vocab:
                vocab[b] = len(vocab)
        return vocab, []

    def _build_merge_ranks(self) -> None:
        self.merge_ranks: Dict[Tuple[str, str], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }

    # ---------------------------------------------------------------------
    # Training
    # ---------------------------------------------------------------------

    def train(self, corpus: Iterable[str], vocab_size: int) -> None:
        """Learn BPE merges from ``corpus`` until ``vocab_size`` is reached.

        Args:
            corpus: Iterable of raw text strings.
            vocab_size: Target vocabulary size (must be >= current size).
        """
        # Reset to seed vocab (preserves special tokens).
        self.vocab, self.merges = self._seed_vocab()

        # Pre-tokenize and byte-map the whole corpus. Each unique pre-token
        # is stored with its frequency, and as a tuple of symbols.
        word_freqs: Counter = Counter()
        for text in corpus:
            for pre in re.findall(PAT, text):
                # Convert UTF-8 bytes -> unicode chars via byte_encoder.
                mapped = "".join(self.byte_encoder[b] for b in pre.encode("utf-8"))
                word_freqs[mapped] += 1

        # Each word becomes a tuple of single-character symbols.
        words: List[Tuple[List[str], int]] = [
            (list(w), f) for w, f in word_freqs.items()
        ]

        target_merges = vocab_size - len(self.vocab)
        if target_merges <= 0:
            self._build_merge_ranks()
            return

        for _ in range(target_merges):
            pair_counts: Counter = Counter()
            for symbols, freq in words:
                for a, b in zip(symbols[:-1], symbols[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            best, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                # No pair repeats — stop early to avoid pointless merges.
                break

            # Apply the merge everywhere.
            new_symbol = best[0] + best[1]
            self.merges.append(best)
            self.vocab[new_symbol] = len(self.vocab)

            new_words: List[Tuple[List[str], int]] = []
            for symbols, freq in words:
                if len(symbols) < 2:
                    new_words.append((symbols, freq))
                    continue
                merged: List[str] = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                        merged.append(new_symbol)
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                new_words.append((merged, freq))
            words = new_words

        self._build_merge_ranks()

    # ---------------------------------------------------------------------
    # Encoding
    # ---------------------------------------------------------------------

    def _bpe(self, word: str) -> List[str]:
        """Apply BPE merges to a single (already byte-mapped) word."""
        if not word:
            return []
        symbols = list(word)
        while len(symbols) > 1:
            pairs = get_pairs(symbols)
            # Find the pair with the lowest (highest-priority) rank.
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = float("inf")
            for p in pairs:
                r = self.merge_ranks.get(p)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            # Merge all occurrences of best_pair in symbols.
            new_symbols: List[str] = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    new_symbols.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols

    def encode(self, text: str, add_special: bool = False) -> List[int]:
        """Encode ``text`` into a list of token ids.

        Special tokens occurring literally in the text are preserved as
        their reserved ids (they are not BPE'd).
        """
        ids: List[int] = []
        if add_special and self.bos_id is not None:
            ids.append(self.bos_id)

        # Split out any literal special tokens so we don't BPE them.
        segments = self._special_re.split(text)
        for seg in segments:
            if seg == "":
                continue
            if seg in self.special_inv:
                ids.append(self.vocab[seg])
                continue
            for pre in re.findall(PAT, seg):
                mapped = "".join(self.byte_encoder[b] for b in pre.encode("utf-8"))
                for sym in self._bpe(mapped):
                    ids.append(self.vocab.get(sym, self.unk_id))
        if add_special and self.eos_id is not None:
            ids.append(self.eos_id)
        return ids

    # ---------------------------------------------------------------------
    # Decoding
    # ---------------------------------------------------------------------

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        """Decode ids back to a string.

        Special tokens are skipped if ``skip_special`` is True, otherwise
        they are emitted verbatim (e.g. ``<eos>``).
        """
        inv_vocab = {i: t for t, i in self.vocab.items()}
        out_bytes = bytearray()
        for i in ids:
            tok = inv_vocab.get(i, self.special["unk"])
            if tok in self.special_inv:
                if skip_special:
                    continue
                # We can't easily decode special tokens to bytes; emit nothing
                # or append a space. We choose to append the token text.
                continue
            for c in tok:
                b = self.byte_decoder.get(c)
                if b is not None:
                    out_bytes.append(b)
        return out_bytes.decode("utf-8", errors="replace")

    # ---------------------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def save(self, path: str) -> None:
        """Persist the tokenizer to ``path`` as JSON."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
            "special": self.special,
        }
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def load(self, path: str) -> None:
        """Load the tokenizer from a JSON file written by :meth:`save`."""
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        self.vocab = {k: int(v) for k, v in payload["vocab"].items()}
        self.merges = [tuple(m) for m in payload["merges"]]
        self.special = payload.get("special", dict(SPECIAL_TOKENS))
        self.special_inv = {v: k for k, v in self.special.items()}
        self._build_merge_ranks()
        self.pad_id = self.vocab.get(self.special["pad"], 0)
        self.eos_id = self.vocab.get(self.special["eos"], 1)
        self.bos_id = self.vocab.get(self.special["bos"], 2)
        self.unk_id = self.vocab.get(self.special["unk"], 3)
        self._special_re = re.compile(
            "|".join(re.escape(t) for t in self.special.values())
        )

    @classmethod
    def from_file(cls, path: str) -> "BPETokenizer":
        """Convenience: build a tokenizer by loading ``path``."""
        tok = cls()
        tok.load(path)
        return tok

    # ---------------------------------------------------------------------
    # Tiny pre-baked vocab (so scripts run without training)
    # ---------------------------------------------------------------------

    @classmethod
    def tiny(cls) -> "BPETokenizer":
        """Return a tiny, pre-baked tokenizer (special + 256 byte tokens, no merges).

        Useful for smoke-testing the model/training loop without first
        training a BPE on a dataset.
        """
        return cls()

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return (
            f"BPETokenizer(vocab_size={self.vocab_size}, "
            f"merges={len(self.merges)}, special={len(self.special)})"
        )
