"""Building-block layers: norms, embeddings, feed-forward (SwiGLU)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


class LayerNorm(nn.Module):
    """Standard LayerNorm (mean/var over the last dim, with optional bias)."""

    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim)) if bias else None
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], self.weight, self.bias, self.eps)


class RMSNorm(nn.Module):
    """Root Mean Square LayerNorm (Zhang & Sennrich, 2019).

    Unlike LayerNorm, RMSNorm does not subtract the mean and has no bias —
    it only rescales by the RMS of the activations. Empirically works as
    well as LayerNorm for LLMs while being slightly cheaper.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute RMS in fp32 for numerical stability with fp16/bf16 inputs.
        dtype = x.dtype
        x = x.float()
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        x = x * rms
        return (x.to(dtype)) * self.weight


def build_norm(name: str, dim: int) -> nn.Module:
    """Factory: build a norm by name (``rmsnorm`` or ``layernorm``)."""
    if name == "rmsnorm":
        return RMSNorm(dim)
    if name == "layernorm":
        return LayerNorm(dim)
    raise ValueError(f"unknown norm: {name}")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------


class TokenEmbedding(nn.Module):
    """Thin wrapper around ``nn.Embedding`` with explicit init."""

    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.dim = dim

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.embedding(idx)


# ---------------------------------------------------------------------------
# Feed-forward (SwiGLU)
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block.

    SwiGLU(x) = (Swish(x @ W_gate) * (x @ W_up)) @ W_down.

    Compared to the classic ReLU FFN ``ReLU(x @ W1) @ W2``, SwiGLU adds a
    gating path that empirically improves quality at the same param budget.
    We split the inner dim symmetrically: ``n_inner`` is the *output* of
    each of the gate/up projections (so total hidden is ``2 * n_inner``).
    """

    def __init__(self, n_embd: int, n_inner: int, bias: bool = False) -> None:
        super().__init__()
        self.gate = nn.Linear(n_embd, n_inner, bias=bias)
        self.up = nn.Linear(n_embd, n_inner, bias=bias)
        self.down = nn.Linear(n_inner, n_embd, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class FeedForward(nn.Module):
    """Standard 2-layer MLP with GELU (used as an alternative to SwiGLU)."""

    def __init__(self, n_embd: int, n_inner: int, bias: bool = True) -> None:
        super().__init__()
        self.fc1 = nn.Linear(n_embd, n_inner, bias=bias)
        self.fc2 = nn.Linear(n_inner, n_embd, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def build_ffn(name: str, n_embd: int, n_inner: int) -> nn.Module:
    """Factory: build a feed-forward block by name."""
    if name in ("swiglu", "swiglu_no_bias"):
        return SwiGLU(n_embd, n_inner, bias=False)
    if name == "gelu":
        return FeedForward(n_embd, n_inner, bias=True)
    raise ValueError(f"unknown FFN: {name}")
