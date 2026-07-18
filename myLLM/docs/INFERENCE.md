# Inference

This document explains the sampling strategies, the KV-cache, and how to
use `myllm`'s inference module for generation. For training see
[TRAINING.md](./TRAINING.md); for fine-tuning see
[FINETUNING.md](./FINETUNING.md).

## Quickstart

```python
from myllm.model.transformer import GPTModel
from myllm.model.utils import load_pretrained
from myllm.tokenizer import BPETokenizer
from myllm.inference.generator import generate, GenerationConfig

tok = BPETokenizer.from_file("data/vocab.json")
model = GPTModel.from_pretrained("checkpoints/small/best.pt")  # or build + load_pretrained
prompt_ids = tok.encode("To be, or not to be")
out_ids = generate(
    model,
    prompt_ids,
    config=GenerationConfig(max_new_tokens=80, temperature=0.8, top_k=40),
)
print(tok.decode(out_ids))
```

For streaming (yields tokens one at a time):

```python
from myllm.inference.generator import stream
for token_id in stream(model, prompt_ids, config=GenerationConfig(max_new_tokens=80)):
    print(tok.decode([token_id]), end="", flush=True)
```

## The KV-cache

Without a cache, generating `T` new tokens from a prompt of length `P`
requires `O((P+T)²)` attention operations: each new token attends to all
previous positions, and we recompute K/V for the prompt every time.

The KV-cache stores the per-layer keys and values computed so far. At
each step we:

1. Run the new token through the model.
2. Compute its K, V (one new row per layer).
3. Append to the cache.
4. Attend against the *full* cache.

Total cost becomes `O(P + T²)` instead of `O((P+T)²)` — the prompt is
processed once.

In `myllm`:

* `myllm/model/kv_cache.py` defines the cache dataclass.
* `myllm/model/attention.py`'s `CausalSelfAttention` accepts a `kv_cache`
  parameter and uses `kv_cache.update(layer_idx, k, v)` to append.
* `myllm/inference/kv_cache_manager.py` wraps the cache with
  position-tracking and auto-trimming (when generation exceeds
  `block_size`).

The `generate()` and `stream()` functions accept a `use_cache: bool`
(default `True`). Set it to `False` to disable the cache (useful for
debugging — non-cached and cached paths must produce identical outputs).

### Cache size

The cache holds `n_layer × 2 × batch × n_head × seq_len × head_dim`
elements. For a 12-layer, 12-head, 768-dim model with 32k context in
bf16:

```
2 × 12 × 1 × 12 × 32768 × 64 × 2 bytes ≈ 1.2 GB
```

For long contexts this dominates memory; consider **sliding-window
attention** or **cache eviction** (not implemented here).

## Sampling strategies

`GenerationConfig` exposes four knobs:

| Knob                 | Range     | Effect                                         |
|----------------------|-----------|------------------------------------------------|
| `temperature`        | 0.0–2.0   | Divides logits. <1 sharpens, >1 flattens. 0 = greedy. |
| `top_k`              | 0–vocab   | Keep only top-k tokens. 0 = disabled.          |
| `top_p`              | 0.0–1.0   | Nucleus sampling: keep smallest set with cum-prob ≥ p. 1.0 = disabled. |
| `repetition_penalty` | 1.0–2.0   | Downweight tokens already in the context. 1.0 = disabled. |

### Temperature

Logits are divided by `T`. As `T → 0`, the distribution becomes a spike
on the argmax (deterministic). As `T → ∞`, the distribution becomes
uniform. Typical values:

* `0.0` — greedy (deterministic, often repetitive)
* `0.7` — focused but varied (good for factual Q&A)
* `1.0` — match training distribution
* `1.2+` — creative / divergent

### Top-k

Keep only the `k` highest-probability tokens, set the rest to `-inf`
before softmax. Prevents the model from sampling very-low-probability
"tail" tokens. `k=40` is a common default; `k=1` is equivalent to greedy.

### Top-p (nucleus)

Keep the smallest set of tokens whose cumulative probability exceeds `p`,
discard the rest. Adapts to the distribution shape: when the model is
confident (one token has 90% prob), the nucleus is small; when it's
uncertain (many tokens with similar prob), the nucleus is large. `p=0.9`
is a common default.

### Repetition penalty

The [CTRL paper](https://arxiv.org/abs/1909.05858) penalty divides logits
of tokens already in the context by `penalty` (if the logit is positive)
or multiplies (if negative). `penalty=1.0` disables; `1.1–1.3` is the
useful range. Higher values push the model away from repetition but can
cause it to drift into unrelated topics.

### Composition

Processors run in this order (see `GenerationConfig.build_processors`):

1. `RepetitionPenalty` (on raw logits)
2. `TemperatureSampler`
3. `TopKSampler`
4. `TopPSampler`
5. Multinomial sampling

For greedy mode (`temperature == 0` or `greedy=True`), only the
repetition penalty (if any) and argmax run.

## Stopping conditions

Generation stops when:

* `max_new_tokens` is reached, or
* `eos_token_id` is produced (if set), or
* the cache exceeds `block_size` and trimming fails (shouldn't happen).

## Greedy vs sampling

* **Greedy** (`greedy=True` or `temperature=0`): deterministic, picks
  argmax each step. Fast, repeatable, but tends to loop.
* **Sampling**: stochastic, more natural text, configurable diversity.
  Always set a seed for reproducibility (`myllm.utils.set_seed`).

## Batching

The current `generate()` function operates on a single sequence (batch
size 1). Batching with different prompt lengths requires left-padding
and an attention mask — left as a future extension (see roadmap in the
README).

## Performance tips

* **Always use the cache** (`use_cache=True`). It's ~10–100× faster for
  long generations.
* **bf16 inference**: cast the model with `model.to(torch.bfloat16)`
  before generation. Halves memory and is ~2× faster on Ampere+ GPUs.
* **Compile (PyTorch 2.0+)**: `model = torch.compile(model)` can give
  10–30% speedup on GPU.
* **Quantize**: see `myllm/utils/quantize.py` for dynamic int8
  quantization (useful on CPU; ~2× smaller, ~10–30% slower on GPU).
