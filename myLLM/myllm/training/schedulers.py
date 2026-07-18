"""Learning-rate schedulers: linear warmup + cosine decay.

The combined schedule is:

* Steps [0, warmup):     lr ramps linearly from 0 → ``lr``.
* Steps [warmup, max):   lr follows cosine decay from ``lr`` → ``min_lr``.
* Steps [max, ∞):        lr stays at ``min_lr``.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional


class CosineSchedulerWithWarmup:
    """LR = ``lr`` * 0.5 * (1 + cos(pi * progress)) after warmup.

    ``progress`` is the fraction of the decay interval elapsed.
    """

    def __init__(
        self,
        optimizer,
        warmup_iters: int,
        max_iters: int,
        lr: float,
        min_lr: float,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_iters = max(0, int(warmup_iters))
        self.max_iters = max(1, int(max_iters))
        self.lr = float(lr)
        self.min_lr = float(min_lr)
        self._step = 0
        # Set initial lr.
        self._set_lr(self._compute_lr(self._step))

    def _compute_lr(self, step: int) -> float:
        if step < self.warmup_iters:
            # Linear warmup from 0 to lr.
            return self.lr * (step + 1) / max(1, self.warmup_iters)
        if step >= self.max_iters:
            return self.min_lr
        # Cosine decay.
        progress = (step - self.warmup_iters) / max(
            1, self.max_iters - self.warmup_iters
        )
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (
            1.0 + math.cos(math.pi * progress)
        )

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def step(self) -> float:
        """Advance one step and return the new learning rate."""
        self._step += 1
        lr = self._compute_lr(self._step)
        self._set_lr(lr)
        return lr

    def get_lr(self) -> float:
        return self._compute_lr(self._step)

    def state_dict(self) -> dict:
        return {"_step": self._step}

    def load_state_dict(self, state: dict) -> None:
        self._step = state.get("_step", 0)
        self._set_lr(self._compute_lr(self._step))


class LinearSchedulerWithWarmup:
    """Linear warmup then linear decay to ``min_lr``."""

    def __init__(
        self,
        optimizer,
        warmup_iters: int,
        max_iters: int,
        lr: float,
        min_lr: float,
    ) -> None:
        self.optimizer = optimizer
        self.warmup_iters = max(0, int(warmup_iters))
        self.max_iters = max(1, int(max_iters))
        self.lr = float(lr)
        self.min_lr = float(min_lr)
        self._step = 0
        self._set_lr(self._compute_lr(0))

    def _compute_lr(self, step: int) -> float:
        if step < self.warmup_iters:
            return self.lr * (step + 1) / max(1, self.warmup_iters)
        if step >= self.max_iters:
            return self.min_lr
        progress = (step - self.warmup_iters) / max(
            1, self.max_iters - self.warmup_iters
        )
        return self.lr + (self.min_lr - self.lr) * progress

    def _set_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

    def step(self) -> float:
        self._step += 1
        lr = self._compute_lr(self._step)
        self._set_lr(lr)
        return lr

    def get_lr(self) -> float:
        return self._compute_lr(self._step)


def build_scheduler(
    optimizer,
    warmup_iters: int,
    max_iters: int,
    lr: float,
    min_lr: float,
    kind: str = "cosine",
):
    """Factory: build a scheduler by name."""
    if kind == "cosine":
        return CosineSchedulerWithWarmup(optimizer, warmup_iters, max_iters, lr, min_lr)
    if kind == "linear":
        return LinearSchedulerWithWarmup(optimizer, warmup_iters, max_iters, lr, min_lr)
    raise ValueError(f"unknown scheduler: {kind}")
