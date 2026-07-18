"""Instruction dataset (alpaca-style JSONL).

Each line of the input file should be a JSON object with fields:

    {"instruction": "...", "input": "...", "output": "..."}

(optionally also "system": "...").

We render each example through a templating function so the model learns
to produce ``<|response|>...`` after ``<|instruction|>...``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
from torch.utils.data import Dataset

from ..tokenizer.base import Tokenizer
from ..tokenizer.special_tokens import INSTRUCTION, RESPONSE, SYSTEM, EOS


@dataclass
class InstructionExample:
    """One alpaca-style instruction example."""

    instruction: str
    input: str = ""
    output: str = ""
    system: str = ""

    def to_prompt(self) -> str:
        """Render as a plain-text prompt (without the response)."""
        parts = []
        if self.system:
            parts.append(f"{SYSTEM}\n{self.system}")
        instr = self.instruction
        if self.input:
            instr = f"{self.instruction}\n{self.input}"
        parts.append(f"{INSTRUCTION}\n{instr}")
        parts.append(f"{RESPONSE}\n")
        return "\n".join(parts)

    def to_full(self) -> str:
        """Render the full example (prompt + output + EOS)."""
        return self.to_prompt() + self.output + EOS

    @classmethod
    def from_dict(cls, d: dict) -> "InstructionExample":
        return cls(
            instruction=d.get("instruction", ""),
            input=d.get("input", ""),
            output=d.get("output", ""),
            system=d.get("system", ""),
        )


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield JSON objects from a ``.jsonl`` file (one JSON per line)."""
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_instruction_examples(path: str | Path) -> List[InstructionExample]:
    """Load all alpaca-style examples from a JSONL file."""
    return [InstructionExample.from_dict(d) for d in iter_jsonl(path)]


class InstructionDataset(Dataset):
    """Tokenised instruction dataset.

    The loss is computed *only* on the response tokens (the prompt tokens
    have their targets set to ``-100`` so cross-entropy ignores them).
    """

    def __init__(
        self,
        tokenizer: Tokenizer,
        path: Optional[str | Path] = None,
        examples: Optional[List[InstructionExample]] = None,
        block_size: int = 512,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.block_size = block_size
        if examples is None:
            if path is None:
                raise ValueError("either `path` or `examples` must be provided")
            examples = load_instruction_examples(path)
        self.examples = examples
        # Pre-tokenise prompt lengths so we can mask them out in __getitem__.
        self._prompt_lens = [
            len(tokenizer.encode(ex.to_prompt())) for ex in examples
        ]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        ex = self.examples[idx]
        prompt_len = self._prompt_lens[idx]
        full_ids = self.tokenizer.encode(ex.to_full())
        # Truncate (right) to block_size + 1.
        if len(full_ids) > self.block_size + 1:
            full_ids = full_ids[: self.block_size + 1]
        # Build x and y.
        x = full_ids[:-1]
        y = full_ids[1:].copy()
        # Mask out prompt tokens in y so loss is computed only on response.
        # ``prompt_len`` counts tokens in the prompt (including the trailing
        # newline of ``RESPONSE``). The first ``prompt_len - 1`` shifted
        # targets correspond to predicting within the prompt.
        n_prompt_in_y = max(0, prompt_len - 1)
        for i in range(min(n_prompt_in_y, len(y))):
            y[i] = -100
        # Pad to block_size with pad token (and -100 for y).
        pad = self.tokenizer.pad_id
        while len(x) < self.block_size:
            x.append(pad)
            y.append(-100)
        return (
            torch.tensor(x[: self.block_size], dtype=torch.long),
            torch.tensor(y[: self.block_size], dtype=torch.long),
        )

    def __repr__(self) -> str:
        return (
            f"InstructionDataset(n_examples={len(self.examples)}, "
            f"block_size={self.block_size})"
        )
