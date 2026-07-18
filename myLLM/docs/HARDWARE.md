# Hardware guide

Concrete numbers for picking hardware, sizing memory, and choosing
between CPU / CUDA / MPS / quantization.

## Param → memory table

The memory cost of a model has three components:

| Component      | Per param | Notes                                   |
|----------------|-----------|-----------------------------------------|
| Model weights  | 2 bytes (fp16/bf16), 4 bytes (fp32) | What you load.        |
| Gradients      | 2 or 4 bytes | Only during training (same as weights). |
| Optimizer state| 4–8 bytes | AdamW keeps 2 moments × 4 bytes (fp32). |

So for **training** with AdamW + fp16 master weights:

```
Training memory ≈ params × (2 + 2 + 8) = 12 × params bytes
```

For **inference** (no optimizer, no gradients):

```
Inference memory ≈ params × (2 or 4) bytes
```

| Params | Inference fp16 | Inference fp32 | Training fp16+AdamW | Training int8+LoRA |
|--------|----------------|----------------|---------------------|--------------------|
| 1M     | 2 MB           | 4 MB           | 12 MB               | ~6 MB              |
| 10M    | 20 MB          | 40 MB          | 120 MB              | ~25 MB             |
| 50M    | 100 MB         | 200 MB         | 600 MB              | ~110 MB            |
| 100M   | 200 MB         | 400 MB         | 1.2 GB              | ~210 MB            |
| 300M   | 600 MB         | 1.2 GB         | 3.6 GB              | ~620 MB            |
| 1B     | 2 GB           | 4 GB           | 12 GB               | ~2.1 GB            |
| 7B     | 14 GB          | 28 GB          | 84 GB               | ~15 GB             |
| 70B    | 140 GB         | 280 GB         | 840 GB              | ~150 GB            |

For `myllm`'s configs (with `batch_size=12`, `block_size=128` on tiny):

| Config   | Params | Inference | Training (batch × block = 12 × 128 = 1.5k tokens) |
|----------|--------|-----------|---------------------------------------------------|
| tiny     | ~1M    | 2 MB      | ~12 MB + ~30 MB activations ≈ **50 MB**           |
| small    | ~10M   | 20 MB     | ~120 MB + ~80 MB activations ≈ **250 MB**         |
| medium   | ~70M   | 140 MB    | ~840 MB + ~200 MB activations ≈ **1.1 GB**        |
| base     | ~200M  | 400 MB    | ~2.4 GB + ~400 MB activations ≈ **3 GB**          |

The "activations" estimate scales as `batch × block × n_embd × n_layer × ~10`
(tunable by activation checkpointing, not implemented here).

## CUDA vs MPS vs CPU

| Backend  | Best for                  | fp16 | bf16 | Flash attn | Notes                              |
|----------|---------------------------|------|------|------------|------------------------------------|
| CUDA     | Everything ≥ 10M params   | ✅   | ✅   | ✅ (SDPA)  | The default for serious training.  |
| MPS      | Apple Silicon dev / toys  | ⚠️   | ✅   | ❌ (uses SDPA path) | Works for tiny/small; some ops unsupported. |
| CPU      | Smoke tests only          | ❌   | ❌   | ❌         | 10–50× slower than CUDA.           |

`myllm/utils/device.py:pick_device("auto")` picks CUDA > MPS > CPU. For
debugging, force CPU to get clearer error messages.

### CUDA tips

* `nvidia-smi -l 1` to monitor GPU utilisation. If utilisation is <50%,
  your bottleneck is the dataloader — increase `num_workers` in
  `make_dataloader` or prefetch.
* `torch.backends.cudnn.benchmark = True` (set by `set_seed(deterministic=False)`)
  speeds up training when input sizes are constant.
* Use `fused=True` AdamW (default in `build_optimizer`); ~10–20% faster.

### MPS tips

* bf16 is supported on M-series; fp16 can be unstable — prefer bf16.
* Some operations fall back to CPU silently (check for warnings). The
  KV-cache SDPA path may not be fused — expect slower generation.
* `torch.cuda.amp.GradScaler` is not available on MPS; the Trainer
  automatically disables it (bf16 doesn't need scaling).

### CPU tips

* Disable AMP (`amp: false`, `dtype: float32`). CPU fp16 paths are
  slower than fp32.
* For 4× smaller memory at the cost of speed, use
  `myllm.utils.quantize.quantize_model_int8(model)` for inference.
* Use `torch.set_num_threads(N)` to control thread count — defaulting
  to all cores is usually right for matmuls.

## Quantization

`myllm/utils/quantize.py` exposes:

* `dynamic_quantize_linear(model, dtype=torch.qint8)` — uses
  `torch.ao.quantization.quantize_dynamic` to convert `nn.Linear`
  weights to int8 (or fp16). Activations stay fp32 and are quantized
  on-the-fly during the matmul.
* `quantize_model_int8(model)` — shorthand for the above with int8.
* `quantize_model_fp16(model)` — shorthand for fp16.
* `report_size(model)` — print param count + estimated sizes.

### Expected speedups

| Backend | fp32 | int8 dyn | fp16 dyn |
|---------|------|----------|----------|
| CPU     | 1×   | ~2×      | ~0.5× (slower!) |
| CUDA    | 1×   | ~0.7×    | ~1×      |

Dynamic int8 quantization is mainly a **CPU inference** technique. On
CUDA, fp16/bf16 casting (not int8) is the right choice — it halves
memory and is ~2× faster.

For real GPU int4/int8 inference, use `bitsandbytes` or `GPTQ`/`AWQ`
implementations — they require kernel-level support that's outside the
scope of this educational codebase.

## Picking a config for your hardware

| Hardware              | Recommended config       | Why                                   |
|-----------------------|--------------------------|---------------------------------------|
| Laptop CPU, 8GB RAM   | `tiny`                   | Smoke tests only; ~50 MB to train.    |
| Laptop CPU, 16GB RAM  | `tiny` or `small`        | `small` takes ~5 min/1k steps.        |
| M1/M2 Mac (16GB)      | `tiny` or `small` (MPS)  | bf16 on MPS works; expect 2× CPU.     |
| T4 (16GB)             | `small` or `medium`      | `medium` fits with grad_accum.        |
| 3090/4090 (24GB)      | `medium`                 | Comfortable single-GPU.              |
| A100 40GB             | `base`                   | Can push to ~500M params.            |
| A100 80GB / 2× A100   | `base` + bigger          | Hopper/Ampere scale-out.             |

## Estimating training time

A rough rule for decoder-only Transformer training on a single modern GPU:

```
time_per_step ≈ 6 × params × batch × block / FLOPS
```

where `FLOPS` is ~50 TFLOPS for fp16 on a 3090, ~150 TFLOPS on an A100,
and `params × batch × block` is the "tokens processed × param count"
workload (the factor 6 ≈ 2 forward + 4 backward FLOPs per param per
token).

For a 70M model on a 3090 with batch 8, block 512:

```
time_per_step ≈ 6 × 70e6 × 8 × 512 / 50e12 ≈ 3.4 seconds
```

So 10k steps ≈ 9.5 hours. Match this against the `medium.yaml`
config to set realistic expectations.

## Power and cost

A 3090 draws ~350W under load; a typical US electricity rate of
$0.15/kWh means:

```
9.5 hours × 350 W × $0.15/kWh ≈ $0.50 for a 70M training run.
```

For comparison, renting an A100 80GB on Lambda Labs is ~$1.50/hour, so
the same run costs ~$15 in cloud compute. For one-off experiments, cloud
rental wins; for repeated runs, owning a 3090 pays back fast.
