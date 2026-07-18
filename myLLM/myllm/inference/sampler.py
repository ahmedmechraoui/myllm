"""Logits processors (samplers).

Each processor takes the current logits tensor and a context (the ids
generated so far) and returns a modified logits tensor. They compose by
chaining: ``logits -> p1 -> p2 -> ... -> sample``.

Supported processors:
* :class:`TemperatureSampler`
* :class:`TopKSampler`
* :class:`TopPSampler` (nucleus)
* :class:`RepetitionPenalty`
* :class:`GreedySampler` (degenerate sampler that argmaxes)
"""

from __future__ import annotations

import abc
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F


class Sampler(abc.ABC):
    """Abstract base for a logits processor / sampler."""

    @abc.abstractmethod
    def __call__(
        self,
        logits: torch.Tensor,  # shape (batch, vocab) — last position only
        context_ids: torch.Tensor,  # shape (batch, seq) — ids so far
    ) -> torch.Tensor:
        """Return modified logits or sampled token ids.

        Implementations of *processors* return logits; the final
        :class:`GreedySampler` / multinomial sampler returns ids.
        """
        ...


class TemperatureSampler(Sampler):
    """Divide logits by ``temperature``.

    ``temperature < 1`` sharpens the distribution; ``> 1`` flattens it.
    A temperature of 0 is treated as greedy (handled by returning argmax
    logits to large negative infinity everywhere except the argmax).
    """

    def __init__(self, temperature: float) -> None:
        if temperature < 0:
            raise ValueError("temperature must be >= 0")
        self.temperature = float(temperature)

    def __call__(self, logits: torch.Tensor, context_ids: torch.Tensor) -> torch.Tensor:
        if self.temperature == 0.0:
            # Effectively greedy.
            out = torch.full_like(logits, float("-inf"))
            out[torch.arange(logits.size(0)), logits.argmax(dim=-1)] = 0.0
            return out
        return logits / self.temperature


class TopKSampler(Sampler):
    """Keep only the top-k logits, set the rest to -inf."""

    def __init__(self, k: int) -> None:
        self.k = max(1, int(k))

    def __call__(self, logits: torch.Tensor, context_ids: torch.Tensor) -> torch.Tensor:
        k = min(self.k, logits.size(-1))
        topk_vals, _ = torch.topk(logits, k, dim=-1)
        # Threshold = min of top-k per row.
        thresh = topk_vals[:, -1:].expand_as(logits)
        return logits.masked_fill(logits < thresh, float("-inf"))


class TopPSampler(Sampler):
    """Nucleus sampling: keep the smallest set of tokens whose cumulative
    probability exceeds ``p``.
    """

    def __init__(self, p: float) -> None:
        if not 0.0 < p <= 1.0:
            raise ValueError("p must be in (0, 1]")
        self.p = float(p)

    def __call__(self, logits: torch.Tensor, context_ids: torch.Tensor) -> torch.Tensor:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        # Build a mask of tokens to *remove*: those whose cumulative prob
        # exceeds p *after* their inclusion (so we always keep at least 1).
        mask = cum - probs > self.p
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        # Scatter back to original ordering.
        out = torch.full_like(logits, float("-inf"))
        out.scatter_(1, sorted_idx, sorted_logits)
        return out


class RepetitionPenalty(Sampler):
    """Penalise tokens that already appear in ``context_ids``.

    The classic CTRL penalty divides logits of seen tokens by ``penalty``
    (if > 1). Applied to the *raw* logits before temperature/top-k.
    """

    def __init__(self, penalty: float) -> None:
        if penalty < 1.0:
            raise ValueError("penalty must be >= 1.0")
        self.penalty = float(penalty)

    def __call__(self, logits: torch.Tensor, context_ids: torch.Tensor) -> torch.Tensor:
        if self.penalty == 1.0:
            return logits
        for b in range(logits.size(0)):
            ids = context_ids[b].tolist()
            for tid in set(ids):
                # Apply penalty: positive logits -> divide; negative -> multiply.
                if logits[b, tid] > 0:
                    logits[b, tid] /= self.penalty
                else:
                    logits[b, tid] *= self.penalty
        return logits


class GreedySampler(Sampler):
    """Argmax sampler — always picks the highest-probability token."""

    def __call__(self, logits: torch.Tensor, context_ids: torch.Tensor) -> torch.Tensor:
        return logits.argmax(dim=-1, keepdim=True)


def sample_multinomial(logits: torch.Tensor) -> torch.Tensor:
    """Sample one token id per row from a logits distribution.

    Args:
        logits: ``(batch, vocab)`` post-processor logits.

    Returns:
        ``(batch, 1)`` token ids.
    """
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
