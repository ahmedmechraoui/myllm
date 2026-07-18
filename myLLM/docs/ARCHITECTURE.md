# Architecture

This document explains the design of the `myllm` model: a decoder-only
Transformer with RoPE, RMSNorm, SwiGLU FFN, tied embeddings, and a KV-cache
for fast autoregressive inference.

```
                ┌─────────────────────────────────────────┐
   token ids ──▶│  Token Embedding  (lookup, vocab×d)     │
                └────────────────────┬────────────────────┘
                                     │
                  ┌──────────────────┴──────────────────┐
                  │  Transformer Block × N (pre-norm)   │
                  │  ┌───────────────────────────────┐  │
                  │  │ x = x + Attn(RMSNorm(x))      │  │
                  │  │     • causal mask             │  │
                  │  │     • RoPE on Q, K             │  │
                  │  │     • fused QKV projection    │  │
                  │  │     • KV-cache (inference)     │  │
                  │  └───────────────────────────────┘  │
                  │  ┌───────────────────────────────┐  │
                  │  │ x = x + FFN(RMSNorm(x))       │  │
                  │  │     • SwiGLU: down(silu(g(x))*up(x)) │
                  │  └───────────────────────────────┘  │
                  └──────────────────┬──────────────────┘
                                     │
                         ┌───────────┴────────┐
                         │  Final RMSNorm     │
                         └───────────┬────────┘
                                     │
                         ┌───────────┴────────┐
                         │  LM Head (Linear)  │  ← tied to embedding
                         └───────────┬────────┘   if tie_embeddings=true
                                     │
                                  logits (B×T×V)
```

## Why each piece

### Pre-norm (vs post-norm)

In **post-norm** (`x = Norm(x + Sublayer(x))`) the residual stream grows
unboundedly with depth, making optimisation unstable for deep models.
In **pre-norm** (`x = x + Sublayer(Norm(x))`) the residual stream stays
clean — additions don't go through a norm — so gradients flow more
easily. Every modern LLM (GPT-2 onwards, Llama, Mistral, Qwen) uses
pre-norm.

### RMSNorm (vs LayerNorm)

LayerNorm subtracts the mean *and* divides by the standard deviation:
`y = (x - mean) / sqrt(var + eps) * gamma + beta`.

RMSNorm skips the mean-subtraction (the mean of post-attention activations
tends to be near zero anyway) and only divides by the root-mean-square:
`y = x / sqrt(mean(x²) + eps) * gamma`. This saves one reduction op per
forward and (empirically) works just as well. Llama, Mistral and most
post-2022 models use RMSNorm.

### Rotary Position Embedding (RoPE)

Absolute position embeddings (GPT-2, BERT) add a learned vector
`pos_emb[t]` to the token embedding at position `t`. This is simple but
generalises poorly to sequence lengths not seen during training.

RoPE **encodes position by rotating** pairs of dimensions of the query
and key vectors. For a head dimension `d` and position `m`, the
frequency of the `i`-th pair is `θ_i = base^(-2i/d)`, so each pair
rotates at a different rate (low-index pairs rotate slowly, high-index
pairs rotate fast — like a Fourier basis).

The key property: the inner product `<RoPE(q, m), RoPE(k, n)>` depends
only on the *relative* position `m - n`, not the absolute positions.
This means:

* The model can attend to relative positions naturally.
* Context extension is possible: by interpolating the frequency basis
  (NTK-aware, YaRN, etc.), RoPE generalises beyond the training length.

Mathematically, for a 2D pair `(x_2i, x_2i+1)`:

```
[ x'_{2i}   ]   [ cos(m θ_i)  -sin(m θ_i) ] [ x_{2i}   ]
[ x'_{2i+1} ] = [ sin(m θ_i)   cos(m θ_i) ] [ x_{2i+1} ]
```

In our implementation we apply this to the first `rotary_dim` dimensions
of each head; the remaining dimensions (if `rotary_pct < 1.0`) pass
through unchanged.

### Fused QKV projection

Instead of three separate `nn.Linear` layers for Q, K, V
(`3 × (B×T×C) @ (C×C) = 3 GEMM kernel launches`), we use a single
`nn.Linear(C, 3C)` and `split` the result. On GPU this saves two kernel
launches per attention; on CPU the difference is small but still positive.

### SwiGLU feed-forward

The classic Transformer FFN is `ReLU(x @ W1) @ W2`. The "GLU" family
gated variants multiply the activation by a gating path:
`GLU(x) = (x @ W_gate ⊗ act(x @ W_gate)) @ W_down`.

**SwiGLU** uses `Swish(z) = z * sigmoid(z)` as the activation. Empirically
it gives ~0.5–1.0 perplexity improvement over ReLU/GELU FFN at the same
parameter budget, which is why Llama/Mistral/PaLM all use it.

We use **no bias** in the FFN linears (modern practice; saves params with
no quality loss).

### Tied embeddings

The input embedding matrix is `V × d` (vocab × hidden) and the LM head is
`d × V`. They can share weights — the LM head becomes
`logits = x @ embedding.T`. This saves `V × d` parameters (significant
for large vocabs: a 32k × 4096 untied head = 131M params). Small models
benefit most from tying; very large models often untie for slightly
better quality.

### KV-cache

During generation, at step `t` we need:
```
logits[t] = f(q[t], k[0..t], v[0..t])
```
The keys `k[0..t-1]` and values `v[0..t-1]` from previous steps haven't
changed. Naively recomputing them every step is `O(t²)` total; caching
makes generation `O(t)` per step (one new K,V appended per step).

The cache is shaped `(batch, n_head, seq_len, head_dim)` per layer. See
`myllm/model/kv_cache.py` and `myllm/inference/kv_cache_manager.py`.

### Scaled residual init

Without scaling, the variance of the residual stream grows linearly with
depth (`Var(x_{t+1}) ≈ Var(x_t) + Var(sublayer(x_t))`). GPT-2 handles
this by scaling the std of every Linear/Embedding init by
`1 / sqrt(2 * n_layer)` — the `2` accounts for the two residual paths
per block (attention + FFN). See `myllm/model/init.py`.

## Parameter count

For a model with `n_layer=L`, `n_embd=d`, `vocab=V`, `n_inner=4d`:

```
Embedding:           V × d
Per block:
  QKV fused:         3 × d × d
  Output proj:       d × d
  SwiGLU gate/up:    2 × d × 4d = 8 d²
  SwiGLU down:       4d × d = 4 d²
  Norms (×2):        ~4d
  Total per block:   ~12 d²
Final norm:          ~d
LM head (if untied): V × d

Total ≈ L × 12 d²  + 2 V d  (+ small)
```

Examples:

| Config   | L  | d    | V     | Params (tied) |
|----------|----|------|-------|---------------|
| tiny     | 4  | 128  | 256   | ~0.8M         |
| small    | 6  | 384  | 1000  | ~10.6M        |
| medium   | 12 | 768  | 4000  | ~71M          |
| base     | 16 | 1024 | 8000  | ~200M         |

(Actual counts differ slightly because of `n_inner` choices and bias-less
layers; check `GPTModel`'s startup print for the real number.)

## Modularity

Each piece is a separate module so you can swap them:

* `myllm/model/layers.py` — `RMSNorm`, `LayerNorm`, `SwiGLU`, `FeedForward`.
* `myllm/model/attention.py` — `CausalSelfAttention` (RoPE, KV-cache, SDPA).
* `myllm/model/rope.py` — `RotaryEmbedding`, `apply_rotary_pos_emb`.
* `myllm/model/transformer.py` — `TransformerBlock`, `GPTModel`.
* `myllm/model/init.py` — init strategies.

To swap RoPE for ALiBi, for example, you'd replace
`apply_rotary_pos_emb` with an ALiBi bias term added to the attention
scores — everything else stays the same.

## Optional dependencies

* **Flash attention**: we don't require it. PyTorch 2.0+'s
  `F.scaled_dot_product_attention` dispatches to a fused kernel on CUDA
  automatically (and to memory-efficient attention otherwise). No
  `flash-attn` package needed.
* **fused AdamW**: `torch.optim.AdamW(..., fused=True)` is used when
  available (CUDA + PyTorch 2.0+) and silently falls back to the
  unfused path on CPU/MPS.
