"""KV-cache manager.

Wraps :class:`myllm.model.kv_cache.KVCache` with generation-specific
concerns: building it once at the start of a generation, advancing the
position offset each step, and trimming when the cache exceeds the
model's block size (for very long generations).
"""

from __future__ import annotations

from typing import Optional

import torch

from ..model.kv_cache import KVCache


class KVCacheManager:
    """Manages a single :class:`KVCache` for one generation call.

    Attributes:
        cache: The underlying KVCache.
        block_size: Model's max context length (for trimming).
        position: Absolute position of the *next* token to generate.
    """

    def __init__(
        self,
        n_layer: int,
        block_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.cache = KVCache.new(n_layer=n_layer, dtype=dtype, device=device)
        self.block_size = block_size
        self.position = 0

    def reset(self) -> None:
        """Reset the cache and position counter for a fresh generation."""
        self.cache.reset()
        self.position = 0

    def advance(self, n_new_tokens: int) -> None:
        """Advance the absolute position by ``n_new_tokens``."""
        self.position += n_new_tokens
        # If we've exceeded block_size, trim the cache (keep most recent).
        if self.cache.current_len > self.block_size:
            self.cache.trim(self.block_size)

    @property
    def current_len(self) -> int:
        """Number of cached positions."""
        return self.cache.current_len

    def maybe_trim(self) -> None:
        """Trim the cache to ``block_size`` if it has grown too large."""
        if self.cache.current_len > self.block_size:
            self.cache.trim(self.block_size)
