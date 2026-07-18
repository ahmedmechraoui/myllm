# myLLM

A small, educational, from-scratch decoder-only LLM ecosystem in Python.

`myllm` implements every layer of a modern small language-model stack —
tokenizer, model, dataset, trainer, inference, fine-tuning, and a
"personal assistant" ecosystem (memory, RAG, tools, plugins) — in
clean, well-documented Python. Nothing is hidden behind magic. The goal
is to be **readable end-to-end** while still being **runnable** on a
laptop CPU.

> **Status:** educational / research. Use it to learn how LLMs work, to
> bootstrap a small custom model, or as a starting point for a more
> serious codebase. Not a production replacement for HuggingFace
> Transformers.

---

## ✨ Features

- **Model** — decoder-only Transformer with RoPE, RMSNorm, SwiGLU FFN,
  pre-norm, tied/untied embeddings, KV-cache, fused QKV, SDPA
  (PyTorch 2.0+ flash path), scaled residual init.
- **Tokenizer** — byte-level BPE implemented from scratch (uses `regex`
  for GPT-2 pre-tokenization; no tiktoken/sentencepiece). Train, encode,
  decode, save/load, special tokens, and a tiny pre-baked vocab so scripts
  run with zero setup.
- **Dataset** — tiny Shakespeare downloader (Karpathy's URL), generic
  text-file dataset with sliding window, alpaca-style instruction
  dataset, efficient collate with padding + attention masking.
- **Training** — full Trainer with AdamW (fused where available), cosine
  LR + warmup, gradient accumulation, mixed precision (fp16/bf16),
  gradient clipping, checkpoint save/load with resume, periodic eval,
  JSONL logging, loss plotting (matplotlib, optional), token-accuracy
  metric.
- **Inference** — logits processors for temperature, top-k, top-p
  (nucleus), repetition penalty. Streaming token-by-token generator
  using the KV-cache. Greedy + sampling modes.
- **Fine-tuning** — real LoRA implementation (inject low-rank A/B into
  `nn.Linear`, with merge/unmerge). `InstructionTuner` subclass for
  alpaca-style data. Conversation templating for multi-turn chat.
- **Ecosystem (personal assistant)**:
  - `memory.py` — short-term rolling window + sqlite-backed long-term
    store, summarisation hook, recency/keyword retrieval.
  - `rag.py` — local knowledge base: chunk by sentence+overlap, embed
    with a pure-python hashed TF-IDF vectorizer, cosine retrieve top-k,
    augment prompts. (Swap in a real embedder for production.)
  - `tools.py` — registry pattern with built-in calculator (safe `ast`
    eval), datetime, web_fetch stub. Tool-calling loop detects
    `<tool>name|args</tool>` and `{"tool": ...}` JSON calls in model
    output and executes them.
  - `plugins.py` — dynamic loader for `plugins/*.py` (each exposes
    `register(pm)`).
  - `assistant.py` — `AssistantAgent` that orchestrates system prompt →
    memory → RAG → tools → model.generate → post-process → update memory.
- **Serving** — `scripts/serve.py` is a FastAPI app with `/chat`
  (SSE streaming), `/generate`, `/health`, `/memory`, `/rag/add`,
  `/rag/search`, with CORS. Falls back to **stub mode** if no checkpoint
  is loaded.
- **Configs** — five YAMLs: `tiny` (~1M), `small` (~10M), `medium`
  (~70M), `base` (~200M), `finetune_lora`.
- **Docs** — five markdown docs explaining architecture, training,
  inference, fine-tuning, and hardware (with concrete numbers).

---

## 📦 Install

```bash
git clone <your-fork-url>
cd myLLM
pip install -e .            # installs the `myllm` package + minimal deps
# Optional extras:
pip install -e '.[train]'  # adds torch + matplotlib
pip install -e '.[serve]'  # adds fastapi + uvicorn
pip install -e '.[all]'    # everything
```

Or just `pip install -r requirements.txt` for the full set.

**Python 3.10+** required. **PyTorch 2.0+** strongly recommended (uses
`F.scaled_dot_product_attention` and fused AdamW).

---

## 🚀 Quickstart

### 1. Train on tiny Shakespeare (smoke test, CPU-friendly)

```bash
# Download the dataset (~1MB).
python scripts/prepare_data.py --dataset shakespeare

# (Optional) Train a BPE tokenizer.
python scripts/train_tokenizer.py --data data/input.txt --vocab_size 1000 --out data/vocab.json

# Train the tiny model (~1M params, a few minutes on CPU).
python scripts/train.py --config configs/tiny.yaml

# Evaluate + sample.
python scripts/evaluate.py --checkpoint checkpoints/tiny/final.pt --sample "To be, or"
```

If you skip the tokenizer step, training falls back to the tiny
pre-baked vocab (special tokens + 256 byte tokens) — the loop still
runs end-to-end.

### 2. Chat with the ecosystem (no checkpoint needed)

```bash
python scripts/chat.py
```

The chatbot runs in **stub mode** if no checkpoint is loaded: it echoes
your input, demonstrates tool calling, persists memory to a sqlite file,
and lets you explore the RAG + plugins wiring before training a model.
Try:

```
you> Hi, what tools do you have?
you> <tool>calculator|expression=2+2</tool>
you> quit
```

### 3. Serve the API

```bash
pip install -e '.[serve]'
python scripts/serve.py --port 8000
# Then in another terminal:
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H 'Content-Type: application/json' -d '{"message":"hi"}'
curl -X POST http://localhost:8000/rag/add -H 'Content-Type: application/json' -d '{"text":"myLLM is a tiny LLM ecosystem","source":"readme"}'
curl -X POST http://localhost:8000/rag/search -H 'Content-Type: application/json' -d '{"query":"what is myLLM","top_k":3}'
```

### 4. Fine-tune with LoRA

```bash
# After you have a base checkpoint (e.g. from step 1):
python scripts/finetune.py --config configs/finetune_lora.yaml
```

The script writes a tiny synthetic instruction file if you don't have
one, so you can verify the wiring immediately. See
[docs/FINETUNING.md](docs/FINETUNING.md) for the LoRA math + practical
tips.

---

## 🏗 Architecture

```
                ┌─────────────────────────────────────────┐
   token ids ──▶│  Token Embedding  (lookup, vocab×d)     │
                └────────────────────┬────────────────────┘
                                     │
                  ┌──────────────────┴──────────────────┐
                  │  Transformer Block × N (pre-norm)   │
                  │  x = x + Attn(RMSNorm(x))           │  ← causal, RoPE, KV-cache
                  │  x = x + FFN(RMSNorm(x))            │  ← SwiGLU
                  └──────────────────┬──────────────────┘
                                     │
                         ┌───────────┴────────┐
                         │  Final RMSNorm     │
                         │  LM Head (tied?)   │
                         └───────────┬────────┘
                                     │
                                  logits (B×T×V)
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full explanation
of every design choice (pre-norm, RMSNorm, RoPE, SwiGLU, fused QKV,
scaled residual init, tied embeddings, KV-cache).

---

## 📁 Project layout

```
myLLM/
├── README.md                 ← you are here
├── requirements.txt          ← pinned deps (heavy ones marked optional)
├── setup.py                  ← pip-installable package `myllm`
├── .gitignore
├── configs/                  ← tiny / small / medium / base / finetune_lora
├── myllm/                    ← the importable package
│   ├── config.py             ← ModelConfig, TrainConfig, LoRAConfig, Config.from_yaml
│   ├── model/                ← layers, attention (RoPE+KV-cache), transformer, rope,
│   │                           kv_cache, init, utils
│   ├── tokenizer/            ← byte-level BPE from scratch, special tokens
│   ├── dataset/              ← shakespeare, text, instruction, dataloader, utils
│   ├── training/             ← Trainer, optimizers, schedulers, callbacks, metrics
│   ├── inference/            ← generator, sampler (temp/top-k/top-p/rep), kv_cache_manager
│   ├── finetune/             ← LoRA, InstructionTuner, conversation
│   ├── ecosystem/            ← memory, rag, tools, plugins, assistant
│   └── utils/                ← device, quantize, logging, seed
├── scripts/                  ← train_tokenizer, train, finetune, chat, evaluate, prepare_data, serve
├── plugins/                  ← calculator, datetime_tool, echo
├── web/static/               ← placeholder (Next.js UI lives in parent project)
├── data/                     ← downloaded datasets (gitignored)
├── checkpoints/              ← trained checkpoints (gitignored)
└── docs/                     ← ARCHITECTURE, TRAINING, INFERENCE, FINETUNING, HARDWARE
```

---

## 🧪 Examples (Python API)

```python
from myllm.config import Config
from myllm.tokenizer import BPETokenizer
from myllm.model.transformer import GPTModel
from myllm.inference.generator import generate, GenerationConfig

# Load.
cfg = Config.from_yaml("configs/small.yaml")
tok = BPETokenizer.from_file("data/vocab.json")
cfg.model.vocab_size = tok.vocab_size
model = GPTModel(cfg.model)

# Generate.
prompt = tok.encode("To be, or not to be")
out = generate(model, prompt, GenerationConfig(
    max_new_tokens=80, temperature=0.8, top_k=40, top_p=0.9,
))
print(tok.decode(out))
```

```python
from myllm.ecosystem.assistant import AssistantAgent
from myllm.ecosystem.memory import MemoryStore
from myllm.ecosystem.rag import SimpleRAG
from myllm.ecosystem.tools import ToolRegistry

rag = SimpleRAG()
rag.add_text(open("notes.txt").read(), source="notes")
agent = AssistantAgent(memory=MemoryStore(), rag=rag, tools=ToolRegistry())
print(agent.respond("What did my notes say about X?"))
```

---

## 🛣 Roadmap

The project is organised in **six phases**:

1. **Phase 1 — Core model** ✅
   Decoder-only Transformer, RoPE, RMSNorm, SwiGLU, KV-cache.
2. **Phase 2 — Tokenizer + datasets** ✅
   Byte-level BPE, tiny Shakespeare, instruction data, sliding window.
3. **Phase 3 — Training + inference** ✅
   Full Trainer (AMP, grad-accum, cosine LR, callbacks), sampling
   generator with logits processors.
4. **Phase 4 — Fine-tuning** ✅
   LoRA with merge/unmerge, InstructionTuner, conversation templating.
5. **Phase 5 — Ecosystem** ✅
   Memory (short+long term), RAG (TF-IDF), tools (calculator/datetime/
   web_fetch), plugin loader, AssistantAgent orchestrator.
6. **Phase 6 — Polish & scale** 🚧
   - Multi-batch generation with left-padding.
   - Activation checkpointing for memory-constrained training.
   - Real embedder for RAG (sentence-transformers or OpenAI).
   - QLoRA (4-bit base) via bitsandbytes.
   - Distributed training (DDP / FSDP).
   - Web UI (Next.js, in the parent project).

---

## 🖥 Hardware

A quick reference (full table in [docs/HARDWARE.md](docs/HARDWARE.md)):

| Hardware            | Recommended config | Inference memory | Train memory (batch 12) |
|---------------------|--------------------|------------------|-------------------------|
| Laptop CPU, 8GB     | `tiny`             | 2 MB             | ~50 MB                  |
| M1/M2 Mac, 16GB     | `small` (MPS)      | 20 MB            | ~250 MB                 |
| T4 16GB             | `small` or `medium`| 20–140 MB        | 250 MB – 1.1 GB         |
| 3090 / 4090 24GB    | `medium`           | 140 MB           | ~1.1 GB                 |
| A100 40GB           | `base`             | 400 MB           | ~3 GB                   |

`pick_device("auto")` selects CUDA > MPS > CPU automatically.

---

## 🤝 Contributing

PRs welcome. The codebase is intentionally small and readable — please
keep new code in the same style (type hints, docstrings, lazy imports of
optional deps, `python3 -m py_compile` must pass).

---

## 📄 License

MIT. See [LICENSE](./LICENSE) (or just treat the code as MIT-licensed
if no LICENSE file is present — the headers say MIT).
