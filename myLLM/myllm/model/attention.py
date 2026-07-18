"""Multi-head causal self-attention with RoPE and optional KV-cache.

Design notes:

* Pre-norm: the residual stream is normalised *before* attention/FFN, which
  stabilises training deep models (GPT-2, Llama).
* Causal masking: we never attend to future positions. When a KV-cache is
  present we only attend to past+current positions, which is equivalent to
  causal masking because the cache only ever contains past tokens.
* RoPE: applied to Q and K only (V is left unchanged).
* Flash attention: optional — if ``torch.nn.functional.scaled_dot_product_attention``
  is available (PyTorch 2.0+), we use it as it dispatches to a fused kernel
  on CUDA. Otherwise we fall back to a manual matmul + softmax implementation.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .kv_cache import KVCache
from .rope import RotaryEmbedding, apply_rotary_pos_emb


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE and KV-cache support."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.n_embd = config.n_embd
        # Fused QKV projection (saves one GEMM kernel launch vs separate Q/K/V).
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # Output projection.
        self.o_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.dropout = config.dropout

        # RoPE. We pass rotary_dim = head_dim * rotary_pct.
        self.rotary = RotaryEmbedding(
            head_dim=self.head_dim,
            rotary_dim=config.rotary_dim,
            max_seq_len=max(config.block_size, 4096),
            base=config.rotary_base,
        )

        # Expose aliases for LoRA injection (target_modules names).
        self.q_proj = self.k_proj = self.v_proj = None  # set by accessors below

    # ---- LoRA hook helpers -------------------------------------------------
    # LoRA needs references to the underlying ``nn.Linear`` modules named
    # ``q_proj``/``k_proj``/``v_proj``/``o_proj``. We use the fused ``qkv``
    # linear internally, but expose property accessors so that LoRA can
    # transparently wrap the right slices. For simplicity in this
    # educational codebase, LoRA targets the *o_proj* and *qkv* by default
    # (see finetune/lora.py), and these aliases remain None.

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        layer_idx: int = 0,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: ``(batch, seq_len, n_embd)``.
            kv_cache: Optional cache to read/append K,V from.
            layer_idx: Layer index used to key into the cache.
            attn_mask: Optional additive mask of shape ``(seq_len, full_seq_len)``.

        Returns:
            ``(batch, seq_len, n_embd)``.
        """
        B, T, C = x.shape

        # --- QKV projection ---
        qkv = self.qkv(x)  # (B, T, 3C)
        q, k, v = qkv.split(self.n_embd, dim=-1)

        # Reshape to (B, n_head, T, head_dim).
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # --- Apply RoPE ---
        # Cache offset = current cache length (so we don't double-rotate).
        offset = kv_cache.current_len if kv_cache is not None else 0
        cos, sin = self.rotary(T, offset=offset, device=x.device)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        # --- KV-cache update ---
        if kv_cache is not None:
            k_full, v_full = kv_cache.update(layer_idx, k, v)
        else:
            k_full, v_full = k, v

        # --- Attention ---
        # ``full_seq_len`` is the total number of positions we attend over
        # (cached positions + new positions). When using a cache, this can
        # exceed T (the new chunk length).
        full_seq_len = k_full.shape[2]

        # Build additive causal mask of shape (T, full_seq_len).
        # For each new position i (0..T-1, absolute position offset+i), we
        # can attend to all cached positions [0 .. offset+i].
        if attn_mask is None:
            causal_mask = torch.tril(
                torch.ones(T, full_seq_len, device=x.device, dtype=torch.bool)
            )
            # If we have a cache, the rightmost T columns correspond to the
            # new positions. The triangular mask already enforces causality
            # over the *new* positions; the leftmost (full_seq_len - T)
            # columns correspond to past (cached) positions and are fully
            # visible.
            if full_seq_len > T:
                left = torch.ones(
                    T, full_seq_len - T, device=x.device, dtype=torch.bool
                )
                right = causal_mask
                causal_mask = torch.cat([left, right], dim=1)
        else:
            causal_mask = attn_mask

        # Prefer fused SDPA when available (PyTorch 2.0+).
        # ``is_causal=True`` would build the mask internally, but with a KV
        # cache the shape is non-square, so we pass an explicit boolean mask.
        try:
            out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask=causal_mask.unsqueeze(0).unsqueeze(0),
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=False,
            )
        except AttributeError:
            # Fall back to a manual implementation on older PyTorch.
            att = (q @ k_full.transpose(-2, -1)) / math.sqrt(self.head_dim)
            att = att.masked_fill(~causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
            att = F.softmax(att, dim=-1)
            if self.dropout > 0 and self.training:
                att = F.dropout(att, p=self.dropout)
            out = att @ v_full

        # Reshape back and project.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.o_proj(out)
