"""Multi-turn conversation data structures and templating.

A :class:`Conversation` is a list of :class:`Message` objects. Each message
has a ``role`` (one of ``"system"``, ``"user"``, ``"assistant"``) and
``content``.

The templating renders a conversation into a single token stream using
the project's special tokens (``<|system|>``, ``<|instruction|>``,
``<|response|>``, ``<eos>``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from ..tokenizer.base import Tokenizer
from ..tokenizer.special_tokens import (
    EOS,
    INSTRUCTION,
    RESPONSE,
    SYSTEM,
)


@dataclass
class Message:
    """A single chat message."""

    role: str  # "system" | "user" | "assistant"
    content: str

    def render(self) -> str:
        if self.role == "system":
            return f"{SYSTEM}\n{self.content}"
        if self.role == "user":
            return f"{INSTRUCTION}\n{self.content}"
        if self.role == "assistant":
            return f"{RESPONSE}\n{self.content}{EOS}"
        raise ValueError(f"unknown role: {self.role}")


@dataclass
class Conversation:
    """An ordered list of messages."""

    messages: List[Message] = field(default_factory=list)

    def add_system(self, content: str) -> "Conversation":
        self.messages.append(Message("system", content))
        return self

    def add_user(self, content: str) -> "Conversation":
        self.messages.append(Message("user", content))
        return self

    def add_assistant(self, content: str) -> "Conversation":
        self.messages.append(Message("assistant", content))
        return self

    def render(self, upto: Optional[int] = None) -> str:
        """Render the conversation to text.

        Args:
            upto: If given, render only the first ``upto`` messages.
        """
        msgs = self.messages if upto is None else self.messages[:upto]
        return "\n".join(m.render() for m in msgs)

    def render_prompt_for_next_assistant(self) -> str:
        """Render everything up to (but not including) the next assistant
        turn, ending with the ``<|response|>`` marker so the model can
        generate the assistant's response.
        """
        text = self.render()
        # Append the response marker (no trailing newline — model fills in).
        if not text.endswith("\n"):
            text += "\n"
        text += RESPONSE + "\n"
        return text

    def encode(self, tokenizer: Tokenizer) -> List[int]:
        """Tokenise the rendered conversation."""
        return tokenizer.encode(self.render())

    def encode_prompt_for_next(self, tokenizer: Tokenizer) -> List[int]:
        return tokenizer.encode(self.render_prompt_for_next_assistant())
