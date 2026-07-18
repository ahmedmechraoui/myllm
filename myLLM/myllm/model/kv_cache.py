"""KV-cache for efficient autoregressive inference.

During generation, each step only produces one new token, so recomputing
the full attention over the entire context every step is wasteful. We
cache the per-layer keys and values from previous positions and append
the new ones each step.

The cache is implemented as a simple dataclass-like object that stores
two tensors per layer (key, value), each shaped
``(batch, n_head, seq_len, head_dim)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch


@dataclass
class KVCache:
    """A list-based KV cache (one entry per layer).

    Attributes:
        n_layer: Number of transformer layers (length of the lists).
        dtype: Data type of cached tensors.
        device: Device to store the cache on.
        keys: List of per-layer key tensors (or None if not yet used).
        values: List of per-layer value tensors.
        seq_len: Current sequence length stored in the cache.
    """

    n_layer: int
    dtype: torch.dtype
    device: torch.device
    keys: List[Optional[torch.Tensor]] = field(default_factory=list)
    values: List[Optional[torch.Tensor]] = field(default_factory=list)
    seq_len: int = 0

    def __post_init__(self) -> None:
        if not self.keys:
            self.keys = [None] * self.n_layer
        if not self.values:
            self.values = [None] * self.n_layer

    # --- mutation helpers ---

    def update(
        self,
        layer_idx: int,
        new_key: torch.Tensor,
        new_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new K/V for one layer and return the concatenated tensors.

        Args:
            layer_idx: Index of the layer (0..n_layer-1).
            new_key: ``(batch, n_head, seq_new, head_dim)``.
            new_value: Same shape as new_key.

        Returns:
            ``(k_full, v_full)`` — the full cache for this layer after append.
        """
        if layer_idx >= self.n_layer:
            raise IndexError(f"layer_idx {layer_idx} out of range ({self.n_layer})")
        if self.keys[layer_idx] is None:
            self.keys[layer_idx] = new_key.to(self.dtype).to(self.device)
            self.values[layer_idx] = new_value.to(self.dtype).to(self.device)
        else:
            self.keys[layer_idx] = torch.cat(
                [self.keys[layer_idx], new_key.to(self.dtype).to(self.device)], dim=2
            )
            self.values[layer_idx] = torch.cat(
                [self.values[layer_idx], new_value.to(self.dtype).to(self.device)],
                dim=2,
            )
        return self.keys[layer_idx], self.values[layer_idx]

    # --- introspection ---

    def reset(self) -> None:
        """Clear all cached tensors (e.g. before a new generation)."""
        self.keys = [None] * self.n_layer
        self.values = [None] * self.n_layer
        self.seq_len = 0

    @property
    def current_len(self) -> int:
        """Number of positions currently stored in the cache."""
        if self.keys[0] is None:
            return 0
        return self.keys[0].shape[2]

    def trim(self, max_len: int) -> None:
        """Drop the oldest positions so cache length is at most ``max_len``."""
        for i in range(self.n_layer):
            if self.keys[i] is not None and self.keys[i].shape[2] > max_len:
                self.keys[i] = self.keys[i][:, :, -max_len:, :]
                self.values[i] = self.values[i][:, :, -max_len:, :]

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> "KVCache":
        """Move all cached tensors to ``device`` (optionally cast ``dtype``)."""
        for i in range(self.n_layer):
            if self.keys[i] is not None:
                self.keys[i] = self.keys[i].to(device)
                if dtype is not None:
                    self.keys[i] = self.keys[i].to(dtype)
            if self.values[i] is not None:
                self.values[i] = self.values[i].to(device)
                if dtype is not None:
                    self.values[i] = self.values[i].to(dtype)
        self.device = device
        if dtype is not None:
            self.dtype = dtype
        return self

    @classmethod
    def new(
        cls, n_layer: int, dtype: torch.dtype, device: torch.device
    ) -> "KVCache":
        """Convenience constructor."""
        return cls(n_layer=n_layer, dtype=dtype, device=device)
