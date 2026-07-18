<div align="center">

<img src="public/brand/logo.png" alt="myLLM logo" width="120" height="120" />

# myLLM — Build Your Own LLM From Scratch

A complete, production-quality, open-source small LLM ecosystem.

**Decoder-only Transformer · Byte-level BPE · Training pipeline · Inference engine · LoRA · RAG · Memory · Tools · Plugins**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Next.js 16](https://img.shields.io/badge/Next.js-16-black.svg)](https://nextjs.org/)
[![CI](https://github.com/ahmedmechraoui/myLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedmechraoui/myLLM/actions)

*by **Ahmed Mechraoui***

</div>

---

myLLM is a from-scratch, end-to-end small language model project. It's not a
wrapper around HuggingFace — it's a real GPT-style Transformer written in
PyTorch, with a hand-rolled byte-level BPE tokenizer, a professional training
pipeline, an inference engine with sampling, LoRA fine-tuning, and a
personal-assistant layer (memory, RAG, tool calling, plugins).

On top of the Python project sits a Next.js dashboard that documents and demos
every piece — including a **live chatbot** and a **live tokenizer playground**
that runs the real BPE code.

## ✨ What's inside

### `myLLM/` — the Python LLM ecosystem (73 files, ~6.2K LOC)

| Module | What it does |
| --- | --- |
| `myllm/model/` | Decoder-only Transformer: RoPE, RMSNorm (pre-norm), fused-QKV causal attention w/ KV-cache, SwiGLU FFN, tied embeddings, scaled residual init |
| `myllm/tokenizer/` | Byte-level BPE from scratch — train, encode, decode, save/load, special tokens |
| `myllm/dataset/` | Tiny Shakespeare downloader, sliding-window text dataset, alpaca instruction dataset |
| `myllm/training/` | AdamW (fused), cosine LR + warmup, mixed precision, grad accum, checkpoints, callbacks, perplexity + token accuracy |
| `myllm/inference/` | Temperature / top-k / top-p / repetition penalty, streaming generator w/ KV-cache |
| `myllm/finetune/` | Real LoRA (A/B adapters, merge/unmerge), InstructionTuner, conversation templating |
| `myllm/ecosystem/` | Two-tier memory (sqlite), TF-IDF RAG, tool registry, plugin loader, AssistantAgent orchestrator |
| `scripts/` | `train.py`, `finetune.py`, `chat.py`, `serve.py` (FastAPI+SSE), `evaluate.py`, `prepare_data.py`, `train_tokenizer.py` |
| `configs/` | 5 YAML presets: tiny (~10M) → base (~300M), + `finetune_lora` |
| `docs/` | ARCHITECTURE, TRAINING, INFERENCE, FINETUNING, HARDWARE — with math + RAM tables |

See [`myLLM/README.md`](./myLLM/README.md) for the full Python docs.

### `src/` — the Next.js dashboard

A dark, responsive single-page app at `/` plus a dedicated `/chat` route:

- **Overview** — animated terminal hero, stats, feature pillars
- **Architecture** — interactive forward-pass flow + clickable component cards w/ formulas
- **Configs** — 5 model presets with live detail + hardware budget table
- **Tokenizer** — **live** BPE playground (encode text into token chips, train a fresh vocab)
- **Training** — loss curves, LR schedule, perplexity, checkpoint log (Recharts)
- **Code browser** — reads the real Python source from disk, syntax-highlighted
- **Ecosystem** — AssistantAgent pipeline + feature cards
- **Roadmap** — 6-phase timeline + quickstart commands
- **`/chat`** — full-page streaming chatbot with sampling controls + memory/RAG toggles

### `mini-services/tokenizer-service/`

A zero-dependency Python HTTP server (port 3500) exposing the real BPE
tokenizer so the web UI can encode/decode/train live.

## 🚀 Quickstart

### Train the model (Python)

```bash
cd myLLM
pip install -r requirements.txt
python scripts/prepare_data.py                    # download tiny shakespeare
python scripts/train_tokenizer.py --vocab_size 1000
python scripts/train.py --config configs/small.yaml --device auto
```

### Run the web dashboard

```bash
bun install
bun run dev                                         # Next.js on :3000
python mini-services/tokenizer-service/index.py     # tokenizer API on :3500
```

Then open the **Preview Panel** (the project runs in a sandbox — don't visit
`localhost` directly). Click **Chat** in the header to talk to myLLM.

### Chat (CLI)

```bash
cd myLLM
python scripts/chat.py
```

### Serve (FastAPI)

```bash
cd myLLM
python scripts/serve.py     # http://127.0.0.1:8000  (/chat streams via SSE)
```

### Fine-tune with LoRA

```bash
cd myLLM
python scripts/finetune.py --config configs/finetune_lora.yaml
```

## 🧠 Architecture at a glance

```
tokens → [Token Embedding] → [RoPE on Q,K]
       → ×n_layer {
           RMSNorm → Multi-Head Causal Attention → +residual
           RMSNorm → SwiGLU FFN                  → +residual
         }
       → RMSNorm → LM Head (tied) → logits → softmax
```

- **RoPE** — relative position via rotary rotation (no learned table)
- **RMSNorm (pre-norm)** — stable for deep stacks, no bias, faster than LayerNorm
- **SwiGLU** — gated FFN, better than ReLU MLP at same param budget
- **Fused QKV + KV-cache** — fast training + streaming inference

Full math + design notes: [`myLLM/docs/ARCHITECTURE.md`](./myLLM/docs/ARCHITECTURE.md)

## 🖥️ Hardware guide

| Device | RAM | Train | Infer | Dtype |
| --- | --- | --- | --- | --- |
| CPU (laptop) | 8 GB | ~30M | ~250M | float32 / int8 |
| Apple Silicon (M1) | 16 GB | ~150M | ~1B | bfloat16 (MPS) |
| Apple Silicon (M2/M3 Pro) | 32 GB | ~300M | ~3B | bfloat16 (MPS) |
| NVIDIA RTX 3060 | 12 GB | ~300M | ~3B | float16 / bf16 |
| NVIDIA RTX 4090 | 24 GB | ~1B | ~13B | bfloat16 |
| NVIDIA A100 | 40 GB | ~3B | ~30B | bfloat16 |

More: [`myLLM/docs/HARDWARE.md`](./myLLM/docs/HARDWARE.md)

## 📐 Project structure

```
myLLM/
├── myLLM/                 # the Python LLM project
│   ├── myllm/             # importable package (model, tokenizer, ...)
│   ├── scripts/           # train / chat / serve / finetune / ...
│   ├── configs/           # tiny / small / medium / base / finetune_lora
│   ├── plugins/           # example plugins
│   └── docs/              # ARCHITECTURE / TRAINING / INFERENCE / ...
├── src/                   # Next.js dashboard
│   ├── app/               # / (landing) + /chat + API routes
│   └── components/llm/    # section components
├── mini-services/
│   └── tokenizer-service/ # Python BPE HTTP API (port 3500)
├── public/brand/          # logo & brand assets
├── .github/               # issue templates, PR template, CI, release workflow
├── LICENSE                # MIT — Ahmed Mechraoui
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── CHANGELOG.md
└── README.md              # this file
```

## 🗺️ Roadmap

1. ✅ Tiny GPT core (Transformer + RoPE + SwiGLU)
2. ✅ Tokenizer + dataset (BPE + Shakespeare + instruction)
3. ✅ Training pipeline (AMP, grad accum, cosine LR, checkpoints)
4. ✅ Hardware optimization (CUDA / MPS / CPU, quantization)
5. ✅ Chat interface (CLI + FastAPI + web, sampling, streaming)
6. 🔄 Fine-tuning & ecosystem (LoRA, memory, RAG, tools, plugins)

## 🤝 Contributing

Contributions are welcome! See [`CONTRIBUTING.md`](./CONTRIBUTING.md).
Please follow the [Code of Conduct](./CODE_OF_CONDUCT.md).

## 📄 License

MIT © **Ahmed Mechraoui** — see [`LICENSE`](./LICENSE).

---

<div align="center">

Built with ❤️ & PyTorch by [Ahmed Mechraoui](https://github.com/ahmedmechraoui)

If myLLM helped you, ⭐ the repo — it helps others find it.

</div>
