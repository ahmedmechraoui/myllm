"""Weight initialisation strategies.

The default scheme mirrors GPT-2 / GPT-3 / nanoGPT:

* Linear layers are initialised with a scaled normal: ``N(0, 0.02/sqrt(2*n_layer))``.
  The ``sqrt(2*n_layer)`` factor compensates for residual-path growth so
  that variance stays ~1 through the stack.
* Embeddings: ``N(0, 0.02)``.
* Biases are zero.
* Output projection / LM head: scaled by ``1/sqrt(2*n_layer)``.

We expose ``init_weights`` as the main entry point and a few helpers for
specific module types.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn


def _init_linear(module: nn.Linear, std: float) -> None:
    nn.init.normal_(module.weight, mean=0.0, std=std)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def _init_embedding(module: nn.Embedding, std: float) -> None:
    nn.init.normal_(module.weight, mean=0.0, std=std)


def init_weights(module: nn.Module, n_layer: int, std: float = 0.02) -> None:
    """Apply GPT-style scaled-normal init recursively.

    Args:
        module: The root module (typically the full ``GPTModel``).
        n_layer: Number of transformer blocks — used for residual scaling.
        std: Base std for embeddings.
    """
    # Per-block scaled init: variance is divided by sqrt(2*n_layer) so the
    # residual stack stays well-conditioned.
    residual_std = std / math.sqrt(2.0 * max(n_layer, 1))

    def _apply(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            _init_linear(m, residual_std)
        elif isinstance(m, nn.Embedding):
            _init_embedding(m, std)

    module.apply(_apply)


def xavier_init(module: nn.Module) -> None:
    """Xavier/Glorot uniform init for all linear & embedding submodules."""
    def _apply(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.xavier_uniform_(m.weight)
    module.apply(_apply)


def kaiming_init(module: nn.Module) -> None:
    """Kaiming He init for all linear & embedding submodules."""
    def _apply(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.kaiming_normal_(m.weight)
    module.apply(_apply)


def init_residual_scaled(module: nn.Module, n_layer: int) -> None:
    """Alias for :func:`init_weights` with explicit ``n_layer`` (GPT-2 style)."""
    init_weights(module, n_layer=n_layer, std=0.02)
