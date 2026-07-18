"""Rotary Position Embedding (RoPE).

Reference: Su et al., "RoFormer: Enhanced Transformer with Rotary Position
Embedding" (2021). The core idea is to rotate pairs of dimensions of the
query/key vectors by an angle proportional to their position, which yields
*relative* positional encoding via the inner product of rotated vectors.

For a head dimension ``d`` and position ``m``, the per-pair rotation
frequency is ``theta_i = base^(-2i/d)`` for ``i = 0, ..., d/2 - 1``.
The pair ``(x_{2i}, x_{2i+1})`` is rotated by angle ``m * theta_i``.
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn


def _build_inv_freq(dim: int, base: float, scaling_factor: float = 1.0) -> torch.Tensor:
    """Return the inverse frequencies ``theta_i = 1 / base^(2i/d)``.

    Args:
        dim: Number of dimensions that receive rotary encoding (``rotary_dim``).
        base: Base frequency (typically 10000).
        scaling_factor: Optional length-scaling (used for context extension).

    Returns:
        Tensor of shape ``(dim/2,)``.
    """
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
    return inv_freq / scaling_factor


class RotaryEmbedding(nn.Module):
    """Pre-computes and caches cos/sin tables for RoPE.

    The forward pass returns ``(cos, sin)`` tensors of shape
    ``(seq_len, rotary_dim)`` — already aligned for ``apply_rotary_pos_emb``.
    """

    def __init__(
        self,
        head_dim: int,
        rotary_dim: int,
        max_seq_len: int = 4096,
        base: float = 10000.0,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        if rotary_dim % 2 != 0:
            raise ValueError(f"rotary_dim must be even, got {rotary_dim}")
        self.head_dim = head_dim
        self.rotary_dim = rotary_dim
        self.base = base
        # Register as buffer so it moves with `.to(device)` and is saved.
        inv_freq = _build_inv_freq(rotary_dim, base)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # Pre-build tables up to ``max_seq_len``.
        self._build_cache(max_seq_len, device=device)

    def _build_cache(self, seq_len: int, device: torch.device | None = None) -> None:
        t = torch.arange(seq_len, device=device or self.inv_freq.device).float()
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)  # (seq_len, rotary_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)             # (seq_len, rotary_dim)
        cos = emb.cos()
        sin = emb.sin()
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(
        self, seq_len: int, offset: int = 0, device: torch.device | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return cos/sin for positions ``[offset, offset + seq_len)``."""
        needed = offset + seq_len
        if needed > self.cos_cached.shape[0]:
            self._build_cache(needed, device=device or self.cos_cached.device)
        cos = self.cos_cached[offset : offset + seq_len]
        sin = self.sin_cached[offset : offset + seq_len]
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dim by half: ``[-x_{d/2:}, x_{:d/2}]``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE to query and key tensors.

    Args:
        q: ``(batch, n_head, seq_len, head_dim)``
        k: ``(batch, n_head, seq_len, head_dim)``
        cos, sin: ``(seq_len, rotary_dim)`` — broadcast along batch/head.

    Returns:
        Rotated q and k (same shapes).
    """
    rotary_dim = cos.shape[-1]
    # Split each head dim into rotary and pass-through parts.
    q_rot = q[..., :rotary_dim]
    q_pass = q[..., rotary_dim:]
    k_rot = k[..., :rotary_dim]
    k_pass = k[..., rotary_dim:]

    # cos/sin: (seq_len, rotary_dim) -> (1, 1, seq_len, rotary_dim)
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]

    q_rot_out = q_rot * cos + rotate_half(q_rot) * sin
    k_rot_out = k_rot * cos + rotate_half(k_rot) * sin

    q_out = torch.cat([q_rot_out, q_pass], dim=-1)
    k_out = torch.cat([k_rot_out, k_pass], dim=-1)
    return q_out.to(q.dtype), k_out.to(k.dtype)
