"""Special tokens used throughout the project.

The set is intentionally small. ``INSTRUCTION`` / ``RESPONSE`` are used by
the instruction-tuning format (alpaca-style templating), and ``SYSTEM``
marks a system-prompt block.
"""

from __future__ import annotations

PAD = "<pad>"
EOS = "<eos>"
BOS = "<bos>"
UNK = "<unk>"
INSTRUCTION = "<|instruction|>"
RESPONSE = "<|response|>"
SYSTEM = "<|system|>"

SPECIAL_TOKENS = {
    "pad": PAD,
    "eos": EOS,
    "bos": BOS,
    "unk": UNK,
    "instruction": INSTRUCTION,
    "response": RESPONSE,
    "system": SYSTEM,
}


def special_token_list() -> list[str]:
    """Return the list of all special token strings (for tokenizer training)."""
    return list(SPECIAL_TOKENS.values())


def is_special_token(s: str) -> bool:
    """Return True if ``s`` is one of the reserved special tokens."""
    return s in SPECIAL_TOKENS.values()
