"""Optimizer construction with parameter-group aware weight decay.

Convolutional/embedding parameters should generally not have weight decay
applied (decay only "matrix" weights — i.e. 2D linear weights — and skip
biases, norms, embeddings and the LM head). This matches GPT-2/3 practice.
"""

from __future__ import annotations

from typing import Iterable, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer


def split_params_for_weight_decay(
    model: nn.Module,
    weight_decay: float,
    no_decay_modules: Tuple[str, ...] = (
        "bias",
        "LayerNorm",
        "RMSNorm",
        "TokenEmbedding",
        "Embedding",
        "lm_head",
        "token_embedding",
    ),
) -> list[dict]:
    """Split model parameters into decay / no-decay groups.

    Args:
        model: The model whose parameters we want to split.
        weight_decay: Weight decay to apply to the decay group (0 on the other).
        no_decay_modules: Substring match against parameter *names* — any
            match goes to the no-decay group.

    Returns:
        A list of two param-group dicts suitable for passing to AdamW.
    """
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Heuristic: 2D+ tensors that don't match any no-decay substring
        # get weight decay; everything else (biases, norms, embeddings) doesn't.
        if param.ndim < 2 or any(s in name for s in no_decay_modules):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    beta1: float = 0.9,
    beta2: float = 0.95,
    fused: bool = True,
) -> Optimizer:
    """Construct an AdamW optimizer with proper weight-decay grouping.

    Tries to use the fused CUDA implementation (PyTorch 2.0+) when available.
    """
    groups = split_params_for_weight_decay(model, weight_decay)
    try:
        opt = torch.optim.AdamW(
            groups, lr=lr, betas=(beta1, beta2), eps=1e-8, fused=fused
        )
    except (TypeError, RuntimeError):
        # ``fused=True`` is unsupported on CPU / older torch.
        opt = torch.optim.AdamW(groups, lr=lr, betas=(beta1, beta2), eps=1e-8)
    return opt
