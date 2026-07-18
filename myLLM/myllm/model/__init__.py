"""Model subpackage: Transformer architecture, RoPE, KV-cache, init."""

from __future__ import annotations

from .config import ModelConfig  # re-export for convenience
from .transformer import GPTModel, TransformerBlock
from .rope import RotaryEmbedding, apply_rotary_pos_emb
from .kv_cache import KVCache
from .utils import count_params, save_pretrained, load_pretrained

__all__ = [
    "ModelConfig",
    "GPTModel",
    "TransformerBlock",
    "RotaryEmbedding",
    "apply_rotary_pos_emb",
    "KVCache",
    "count_params",
    "save_pretrained",
    "load_pretrained",
]
