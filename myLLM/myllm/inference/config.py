"""GenerationConfig — a torch-free dataclass.

Keeping this in a separate module lets the ecosystem package use
:class:`GenerationConfig` (e.g. as a default for ``AssistantAgent``)
without eagerly importing torch. The actual :func:`generate` /
:func:`stream` functions live in ``myllm.inference.generator`` and do
require torch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .sampler import Sampler


@dataclass
class GenerationConfig:
    """Generation hyper-parameters.

    Attributes:
        max_new_tokens: Maximum number of tokens to generate.
        temperature: Sampling temperature (1.0 = unchanged, 0 = greedy).
        top_k: Keep only top-k tokens; 0 disables.
        top_p: Nucleus sampling threshold (0 disables, 1 keeps all).
        repetition_penalty: Penalty applied to already-seen tokens (1 = off).
        use_cache: If True, use the KV-cache for fast autoregressive decoding.
        eos_token_id: Stop generation when this token is produced (or None).
        pad_token_id: Used only for batching (currently single-sequence).
    """

    max_new_tokens: int = 128
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    use_cache: bool = True
    eos_token_id: Optional[int] = None
    pad_token_id: Optional[int] = None

    def build_processors(self, greedy: bool) -> "List[Sampler]":
        """Build the list of logits processors for this config.

        Lazy-imports the sampler implementations (which require torch).
        """
        from .sampler import (
            GreedySampler,
            RepetitionPenalty,
            TemperatureSampler,
            TopKSampler,
            TopPSampler,
            Sampler,
        )
        if greedy or self.temperature == 0.0:
            procs: List[Sampler] = []
            if self.repetition_penalty > 1.0:
                procs.append(RepetitionPenalty(self.repetition_penalty))
            procs.append(GreedySampler())
            return procs
        procs = []
        if self.repetition_penalty > 1.0:
            procs.append(RepetitionPenalty(self.repetition_penalty))
        if self.temperature != 1.0:
            procs.append(TemperatureSampler(self.temperature))
        if self.top_k > 0:
            procs.append(TopKSampler(self.top_k))
        if self.top_p < 1.0:
            procs.append(TopPSampler(self.top_p))
        return procs
