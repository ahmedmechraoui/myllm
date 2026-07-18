# Training

This document covers how to train a `myllm` model, with hyperparameter
guidance and hardware tips. For architecture details see
[ARCHITECTURE.md](./ARCHITECTURE.md); for inference see
[INFERENCE.md](./INFERENCE.md).

## Quickstart

```bash
# 1. (one-time) download tiny shakespeare
python scripts/prepare_data.py --dataset shakespeare

# 2. (optional) train a BPE tokenizer
python scripts/train_tokenizer.py --data data/input.txt --vocab_size 1000 --out data/vocab.json

# 3. train the tiny model (~10M params, runs on CPU in minutes)
python scripts/train.py --config configs/tiny.yaml

# 4. evaluate + sample
python scripts/evaluate.py --checkpoint checkpoints/tiny/final.pt --sample "To be, or"
```

If you skip step 2, training falls back to the **tiny pre-baked tokenizer**
(special tokens + the 256 GPT-2 byte tokens, no merges) so the loop still
runs end-to-end.

## Configs

Each YAML in `configs/` is a self-contained recipe. The top-level keys
are `model:` (architecture), `train:` (loop), `device:` and `out_dir:`.

| Config              | ~Params | Vocab  | Block | Layers | Heads | Embd | Use case             |
|---------------------|---------|--------|-------|--------|-------|------|----------------------|
| `tiny.yaml`         | ~1M     | 256    | 128   | 4      | 4     | 128  | CPU smoke tests      |
| `small.yaml`        | ~10M    | 1000   | 256   | 6      | 6     | 384  | Single-GPU toy LM    |
| `medium.yaml`       | ~70M    | 4000   | 512   | 12     | 12    | 768  | Real toy LM          |
| `base.yaml`         | ~200M   | 8000   | 1024  | 16     | 16    | 1024 | Scalable target      |
| `finetune_lora.yaml`| —       | —      | —     | —      | —     | —    | LoRA instruction FT  |

Override any value on the command line by editing the YAML, or use the
`--max_iters` / `--device` flags supported by `scripts/train.py`.

## Hyperparameter guidance

### Learning rate

Rule of thumb: scale LR roughly as `0.003 * sqrt(params_in_M / 10)`. So:

| Params | LR (max)   | Min LR    | Warmup iters |
|--------|------------|-----------|--------------|
| 1M     | 3e-3       | 1e-4      | 100          |
| 10M    | 1e-3       | 1e-5      | 500          |
| 70M    | 6e-4       | 6e-5      | 1000         |
| 200M   | 3e-4       | 3e-5      | 2000         |

Too-high LR causes loss spikes; too-low LR wastes compute. The cosine
schedule (with `min_lr ≈ 0.1 × lr`) is the safe default.

### Batch size and grad accumulation

The *effective* batch size is `batch_size × grad_accum_steps`. For tiny
shakespeare:

* Effective batch 12–48 tokens × `block_size` is fine for 1–10M params.
* Effective batch 256+ is typical for 100M+ models.

Use `grad_accum_steps` to fit a target effective batch within GPU memory
limits. The Trainer accumulates gradients across micro-batches and only
calls `optimizer.step()` every `grad_accum_steps` micro-steps.

### Mixed precision

* **CUDA**: use `dtype: bfloat16` + `amp: true` (bf16 is numerically
  stable, no gradient scaling needed).
* **MPS** (Apple Silicon): bf16 works on M-series; `amp: true` is supported.
* **CPU**: leave `amp: false` and `dtype: float32` — CPU fp16 path is
  slower than fp32.

### Weight decay

Apply WD only to 2D weight matrices (linear/conv), *not* to biases,
norms, or embeddings. `myllm/training/optimizers.py` does this
automatically. Typical WD is 0.1 for pretraining, 0.0 for LoRA tuning.

### Dropout

Modern LLMs use 0.0 dropout during pretraining (regularisation comes from
data scale + WD). For small models or limited data, 0.1 helps. We set
`dropout: 0.0` for `medium` and `base` configs.

## Checkpointing

The Trainer saves:

* `step_NNN.pt` — periodic checkpoints (every `save_interval`).
* `best.pt` — the checkpoint with the lowest val loss so far.
* `final.pt` — at the end of training.

Each checkpoint contains the model state, optimizer state, scheduler
state, current step, best val loss, and the full config. To resume:

```bash
python scripts/train.py --config configs/small.yaml
# (training crashes or you Ctrl-C)
# Resume by re-running the same command — the Trainer picks up the latest
# checkpoint in checkpoint_dir automatically (config.train.resume=true).
```

## Logging

The default `LoggerCallback` writes to stdout and to
`{checkpoint_dir}/train.log` as JSONL. Lines look like:

```json
{"step": 20, "loss": 5.8321, "lr": 0.0028, "elapsed": 12.34}
{"step": 200, "eval": true, "val_loss": 4.1023, "val_ppl": 60.42, "val_acc": 0.234}
```

A `LossPlotter` callback (uses matplotlib, imported lazily) writes a
`loss.png` at the end of training.

## Hardware tips

| Hardware | Config        | Realistic batch | Time/1k steps | Notes                          |
|----------|---------------|-----------------|---------------|--------------------------------|
| CPU      | tiny          | 12              | ~30s          | Use for smoke tests only.      |
| CPU      | small         | 8               | ~3min         | Painful but works.             |
| T4/3090  | small         | 24              | ~5s           | Sweet spot for toy LMs.        |
| T4/3090  | medium        | 8 + grad_accum 4| ~25s          |                                |
| A100 40G | base          | 8 + grad_accum 8| ~45s          |                                |
| M1 Pro   | tiny/small    | 12              | ~10–60s       | MPS supported (bf16 ok).       |

## Tips for first-time training

1. **Start with `tiny.yaml`** on CPU to validate the loop. It should
   reach val loss ~1.5 on tiny shakespeare within 2k steps (~5 min CPU).
2. **Always overfit a single batch** first: set `max_iters=100`,
   `eval_interval=0`, and confirm the loss goes to ~0. This catches
   bugs in the loss / mask / dataset.
3. **Monitor `val_ppl`** (perplexity). A well-trained tiny shakespeare
   model reaches val_ppl ~5–10 (much better than char-level because BPE
   compresses the text).
4. **Don't trust the loss curve alone** — periodically *sample* from the
   model (the `LoggerCallback` doesn't do this; use `scripts/evaluate.py
   --sample`).
5. **Save early, save often** — `save_interval=500` is a good default;
   drop to `100` when iterating on bugs.

## Common issues

* **OOM during forward**: reduce `batch_size`, enable AMP, or shorten
  `block_size`.
* **Loss is `nan`**: usually LR too high or fp16 overflow. Switch to
  bf16, halve LR, or disable AMP.
* **Loss plateaus immediately**: LR too low, warmup too long, or model
  is too small for the data.
* **Val loss decreases but samples are gibberish**: the model is
  overfitting the training distribution; check that val data is held out.
