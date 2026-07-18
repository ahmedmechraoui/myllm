"""
myllm — a small, from-scratch decoder-only LLM ecosystem.

This package implements, in pure PyTorch where possible:

* A configurable decoder-only Transformer (RoPE, RMSNorm, SwiGLU, KV-cache).
* A byte-level BPE tokenizer (no external tokenization deps).
* Streaming text/instruction datasets with sliding windows.
* A full training loop (AdamW, cosine+warmup, AMP, grad-accum, callbacks).
* Sampling-based inference (temperature, top-k, top-p, repetition penalty).
* LoRA fine-tuning and instruction tuning.
* A "personal assistant" ecosystem: memory, RAG, tools, plugins.

Heavy optional dependencies (matplotlib, fastapi, uvicorn) are imported
lazily so that ``import myllm`` works with only the minimal stack installed.
"""

from __future__ import annotations

__version__ = "0.1.0"

# Re-export the most useful symbols. Keep this list small to avoid
# importing heavy submodules at package import time.
from .config import ModelConfig, TrainConfig, LoRAConfig, FinetuneConfig, Config

__all__ = [
    "__version__",
    "ModelConfig",
    "TrainConfig",
    "LoRAConfig",
    "FinetuneConfig",
    "Config",
]
