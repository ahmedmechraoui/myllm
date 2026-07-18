# Fine-tuning

This document explains LoRA fine-tuning and instruction tuning with
`myllm`. For architecture see [ARCHITECTURE.md](./ARCHITECTURE.md); for
training see [TRAINING.md](./TRAINING.md).

## LoRA: Low-Rank Adaptation

### The math

Given a frozen pretrained linear layer `W ∈ R^{out × in}`, LoRA
replaces the forward pass:

```
y = W x
```

with:

```
y = W x + (α / r) · B A x
```

where:

* `A ∈ R^{r × in}` — a low-rank "down-projection" (init: Kaiming-uniform).
* `B ∈ R^{out × r}` — a low-rank "up-projection" (init: zeros).
* `r` — the rank (typically 4–64).
* `α` — a scaling hyperparameter; effective scaling = `α / r`.

Because `B` is initialised to zero, `BA = 0` initially, so the layer
behaves **exactly like the pretrained one** at step 0. Training only
updates `A` and `B` — `W` is frozen.

### Why it works

The "intrinsic rank" hypothesis (Aghajanyan et al., 2020) says that
fine-tuning updates live in a low-dimensional subspace — so a rank-`r`
approximation captures most of the useful adaptation. Empirically, `r=8`
recovers >95% of full fine-tuning quality on many tasks at <1% of the
trainable parameters.

### Parameter savings

For a `d × d` linear layer:

| Strategy    | Trainable params | % of full |
|-------------|------------------|-----------|
| Full FT     | `d²`             | 100%      |
| LoRA r=4    | `8d`             | `8/d`     |
| LoRA r=8    | `16d`            | `16/d`    |
| LoRA r=64   | `128d`           | `128/d`   |

For a 7B model with `d=4096`, LoRA r=8 reduces trainable params from
~7B to ~17M (0.25%). This is what makes fine-tuning feasible on a
single consumer GPU.

### Merge for inference

For deployment, the LoRA delta can be **merged** into the base weight:

```
W' = W + (α / r) · B A
```

After merging, the forward pass is just `y = W' x` — **zero runtime
overhead** vs the base model. Use `merge_lora(model)` to do this
(see `myllm/finetune/lora.py`). To resume training later, call
`unmerge_lora(model)` first.

## Using LoRA in `myllm`

### Config

```yaml
# configs/finetune_lora.yaml (excerpt)
lora:
  enabled: true
  r: 8
  alpha: 16
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
  merge_for_inference: true
```

`target_modules` matches by **name suffix**. In our `CausalSelfAttention`
the QKV is fused into a single `qkv` linear and the output is `o_proj`,
so the default config wraps `o_proj` (and `qkv` if you add it). Add
`up_proj` / `down_proj` to also adapt the FFN (more capacity, more
params).

### Train

```bash
# 1. Have a pretrained checkpoint (from scripts/train.py).
# 2. Put instruction data in data/alpaca.jsonl (or generate a tiny synthetic one).
python scripts/finetune.py --config configs/finetune_lora.yaml
```

If `data/alpaca.jsonl` doesn't exist, the script writes a tiny synthetic
one so you can verify the wiring before scaling up.

### Merge & deploy

```python
from myllm.finetune.lora import merge_lora
merge_lora(model)  # now model behaves like a regular fine-tuned model
# Save and deploy as usual.
```

## Instruction tuning

The `InstructionDataset` (`myllm/dataset/instruction_dataset.py`)
expects alpaca-style JSONL:

```json
{"instruction": "What is 2+2?", "input": "", "output": "4"}
{"instruction": "Translate to French", "input": "Hello", "output": "Bonjour"}
{"instruction": "Summarise", "input": "<long text>", "output": "<summary>"}
```

Each example is rendered through a template using the project's special
tokens:

```
<|system|>
<optional system message>
<|instruction|>
<instruction>\n<input if any>
<|response|>
<expected output><eos>
```

The **loss is computed only on the response tokens** — the prompt tokens
have their targets set to `-100` so cross-entropy ignores them. This is
the standard recipe (see Alpaca, Vicuna, OpenAI's instruct models).

### Multi-turn conversations

For multi-turn chat data, use `myllm/finetune/conversation.py`'s
`Conversation` class:

```python
conv = Conversation()
conv.add_system("You are a helpful assistant.")
conv.add_user("Hi!")
conv.add_assistant("Hello! How can I help?")
conv.add_user("What's the weather?")
# Render to text:
text = conv.render()
# Or render everything up to the next assistant turn:
prompt = conv.render_prompt_for_next_assistant()
```

Each assistant turn is terminated with `<eos>`. To fine-tune on
multi-turn data, expand each turn into a separate training example
(or compute loss on all assistant turns within one sequence — left as
a future extension).

## Memory and compute

LoRA fine-tuning is dramatically cheaper than full FT:

| Phase         | Memory (7B)      | Trainable params | Hardware         |
|---------------|------------------|------------------|------------------|
| Full FT       | ~80 GB (fp16+AdamW) | 7B            | 2× A100 80G      |
| LoRA r=8      | ~16 GB           | ~17M             | Single 24G GPU   |
| LoRA r=8 + QLoRA int4 base | ~6 GB | ~17M        | Single 12G GPU   |

`myllm` does not implement QLoRA (4-bit base) — that requires the
`bitsandbytes` library. The LoRA code itself is QLoRA-compatible; you'd
just need to swap the base weight storage.

## Practical tips

1. **Start with `r=8`, `α=16`.** This is the canonical default and works
   for most use cases. Increase `r` if the model is underfitting; drop
   to `r=4` for very small datasets.
2. **Target attention first.** Wrapping Q/K/V/O captures most of the
   adaptation. Add FFN if you need more capacity.
3. **LR for LoRA is higher than for full FT.** ~2e-4 is a good default
   (vs ~3e-4 for full FT pretraining at the same scale).
4. **Don't apply weight decay to LoRA params.** They're a tiny fraction
   of the model and regularising them hurts. The `InstructionTuner`
   doesn't override this; set `weight_decay: 0.0` in your finetune config.
5. **Always merge before deployment.** Unmerged LoRA has a small but
   real runtime cost (two extra matmuls per adapted layer).
6. **Eval on held-out instructions.** Train/val split by *example*, not
   by token — you want to confirm the model generalises to unseen
   instructions, not unseen continuations of seen ones.
