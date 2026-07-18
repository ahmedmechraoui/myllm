"""Transformer block and the full GPTModel (decoder-only)."""

from __future__ import annotations

import math
from dataclasses import asdict
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .attention import CausalSelfAttention
from .init import init_weights
from .kv_cache import KVCache
from .layers import TokenEmbedding, SwiGLU, build_ffn, build_norm


class TransformerBlock(nn.Module):
    """A single pre-norm decoder block: ``x = x + Attn(Norm(x))`` then
    ``x = x + FFN(Norm(x))``.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.norm1 = build_norm(config.norm, config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.norm2 = build_norm(config.norm, config.n_embd)
        # Default to SwiGLU (no bias), matching modern LLMs (Llama, Mistral).
        self.ffn = SwiGLU(config.n_embd, config.n_inner, bias=False)
        # Dropout on residual paths (0 in modern LLMs, useful for small models).
        self.dropout = config.dropout

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache, layer_idx=layer_idx)
        x = x + self.ffn(self.norm2(x))
        return x


class GPTModel(nn.Module):
    """Full decoder-only Transformer language model.

    Architecture (top-to-bottom):

        tokens -> token embedding + (no positional embedding — RoPE handles it)
              -> N x TransformerBlock
              -> final norm
              -> LM head (linear, optionally tied to embedding)

    Forward returns either logits (for training/eval) or (logits, loss)
    when targets are provided.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = TokenEmbedding(config.vocab_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config) for _ in range(config.n_layer)]
        )
        self.norm_f = build_norm(config.norm, config.n_embd)
        # Untied LM head by default; tied if config.tie_embeddings.
        if config.tie_embeddings:
            self.lm_head = None  # use embedding weight in forward
        else:
            self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Apply GPT-style init.
        self.apply(lambda m: init_weights(m, n_layer=config.n_layer))

        # Report parameter count.
        n_params = sum(p.numel() for p in self.parameters())
        # Subtract head if tied (already counted via embedding).
        if config.tie_embeddings:
            n_params_with_head = n_params
        else:
            n_params_with_head = n_params
        print(
            f"[GPTModel] n_layer={config.n_layer} n_head={config.n_head} "
            f"n_embd={config.n_embd} vocab={config.vocab_size} "
            f"block_size={config.block_size} -> {n_params_with_head/1e6:.2f}M params"
        )

    # ---- weight tying ----

    def get_lm_head_weight(self) -> torch.Tensor:
        """Return the LM head weight (tied to embedding when configured)."""
        if self.config.tie_embeddings:
            return self.token_embedding.embedding.weight
        return self.lm_head.weight

    # ---- forward ----

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_cache: Optional[KVCache] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.

        Args:
            idx: ``(batch, seq_len)`` token ids.
            targets: Optional ``(batch, seq_len)`` target ids for loss.
            kv_cache: Optional cache for incremental decoding.

        Returns:
            logits ``(batch, seq_len, vocab_size)`` if targets is None,
            otherwise ``(logits, loss)``.
        """
        B, T = idx.shape
        if T > self.config.block_size and kv_cache is None:
            raise ValueError(
                f"seq_len {T} > block_size {self.config.block_size}; "
                "increase block_size or trim input"
            )

        x = self.token_embedding(idx)
        x = self.drop(x)

        for i, block in enumerate(self.blocks):
            x = block(x, kv_cache=kv_cache, layer_idx=i)

        x = self.norm_f(x)
        if self.config.tie_embeddings:
            logits = F.linear(x, self.get_lm_head_weight())
        else:
            logits = self.lm_head(x)

        if targets is None:
            return logits

        # Cross-entropy on flattened tokens.
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-100,
        )
        return logits, loss

    # ---- generation helper (kept here for convenience) ----

    @torch.no_grad()
    def num_parameters(self, only_trainable: bool = True) -> int:
        """Return the total number of (trainable) parameters."""
        return sum(
            p.numel() for p in self.parameters() if (p.requires_grad or not only_trainable)
        )
