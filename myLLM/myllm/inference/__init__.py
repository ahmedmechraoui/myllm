"""Inference subpackage: generation, sampling, KV-cache management.

``GenerationConfig`` is torch-free and exported eagerly. Heavy
torch-dependent symbols (``generate``, ``stream``, the samplers,
``KVCacheManager``) are imported lazily via ``__getattr__`` so that
``import myllm.inference`` doesn't require torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# ``GenerationConfig`` lives in a torch-free submodule, so we can
# re-export it eagerly. The other symbols require torch.
from .config import GenerationConfig

if TYPE_CHECKING:
    from .generator import generate, stream
    from .sampler import (
        Sampler,
        TemperatureSampler,
        TopKSampler,
        TopPSampler,
        RepetitionPenalty,
        GreedySampler,
    )
    from .kv_cache_manager import KVCacheManager

__all__ = [
    "GenerationConfig",
    "generate",
    "stream",
    "Sampler",
    "TemperatureSampler",
    "TopKSampler",
    "TopPSampler",
    "RepetitionPenalty",
    "GreedySampler",
    "KVCacheManager",
]


def __getattr__(name: str):
    import importlib
    _map = {
        "generate": "myllm.inference.generator",
        "stream": "myllm.inference.generator",
        "Sampler": "myllm.inference.sampler",
        "TemperatureSampler": "myllm.inference.sampler",
        "TopKSampler": "myllm.inference.sampler",
        "TopPSampler": "myllm.inference.sampler",
        "RepetitionPenalty": "myllm.inference.sampler",
        "GreedySampler": "myllm.inference.sampler",
        "KVCacheManager": "myllm.inference.kv_cache_manager",
    }
    if name in _map:
        mod = importlib.import_module(_map[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'myllm.inference' has no attribute {name!r}")
