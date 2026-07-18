"""Training metrics: loss, perplexity, token accuracy."""

from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean cross-entropy loss over non-ignored (-100) targets."""
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        targets.view(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def perplexity(loss: float) -> float:
    """Convert a cross-entropy loss to perplexity.

    ``perplexity = exp(loss)``. Guarded against overflow.
    """
    try:
        return math.exp(min(loss, 20.0))
    except OverflowError:
        return float("inf")


@torch.no_grad()
def token_accuracy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> float:
    """Fraction of non-ignored targets predicted correctly.

    Args:
        logits: ``(B, T, vocab)``.
        targets: ``(B, T)`` with -100 for ignored positions.
        ignore_index: Index to skip in the accuracy computation.

    Returns:
        Accuracy as a float in [0, 1].
    """
    preds = logits.argmax(dim=-1)  # (B, T)
    mask = targets != ignore_index
    if mask.sum().item() == 0:
        return 0.0
    correct = (preds == targets) & mask
    return correct.sum().item() / mask.sum().item()


@torch.no_grad()
def evaluate_batch(model, x: torch.Tensor, y: torch.Tensor) -> Dict[str, float]:
    """Return a dict of metrics for a single batch."""
    logits = model(x)
    if isinstance(logits, tuple):
        logits = logits[0]
    loss = compute_loss(logits, y).item()
    acc = token_accuracy(logits, y)
    return {"loss": loss, "ppl": perplexity(loss), "acc": acc}
