# Changelog

All notable changes to **myLLM** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Multi-batch generation with left-padding
- Sentence-transformer embedder for RAG (pluggable interface already in place)
- Distributed training (DDP) for the Base config
- Streaming chat persistence to SQLite via a mini-service

## [1.0.0] — 2025-01-19

### Added — Python LLM ecosystem (`myLLM/`)
- **Model**: decoder-only Transformer with RoPE, RMSNorm (pre-norm), SwiGLU
  FFN, fused-QKV causal self-attention with KV-cache, tied/untied embeddings,
  GPT-style scaled residual init. (`myllm/model/`)
- **Tokenizer**: byte-level BPE from scratch (train/encode/decode/save/load),
  special tokens (PAD/EOS/BOS/UNK/INSTRUCTION/RESPONSE/SYSTEM), tiny
  pre-baked vocab. (`myllm/tokenizer/`)
- **Dataset**: Tiny Shakespeare downloader, sliding-window text dataset,
  alpaca-style instruction dataset (loss masked on prompts), padded collate.
  (`myllm/dataset/`)
- **Training**: full Trainer — AdamW (fused), cosine LR + warmup, grad
  accumulation, mixed precision (fp16/bf16), grad clip, checkpoint
  save/load/resume, callbacks (Logger/Checkpoint/EarlyStopping/LossPlotter),
  perplexity + token accuracy. (`myllm/training/`)
- **Inference**: logits processors (temperature, top-k, top-p, repetition
  penalty), streaming generator with KV-cache, greedy + sampling.
  (`myllm/inference/`)
- **Fine-tuning**: real LoRA (A/B low-rank adapters, merge/unmerge),
  InstructionTuner, conversation templating. (`myllm/finetune/`)
- **Ecosystem**: two-tier memory (short-term + sqlite long-term), TF-IDF RAG
  local knowledge base, tool registry (calculator/datetime/web_fetch),
  plugin loader, AssistantAgent orchestrator. (`myllm/ecosystem/`)
- **Utils**: auto device selection (cuda/mps/cpu), int8 quantization,
  structured logging, seed utility. (`myllm/utils/`)
- **Scripts**: `train.py`, `finetune.py`, `chat.py`, `serve.py` (FastAPI +
  SSE), `evaluate.py`, `prepare_data.py`, `train_tokenizer.py`.
- **Configs**: 5 YAML presets — tiny (~10M), small (~50M), medium (~150M),
  base (~300M), finetune_lora.
- **Docs**: ARCHITECTURE, TRAINING, INFERENCE, FINETUNING, HARDWARE — all
  with math and memory/param tables.
- **Plugins**: 3 example plugins (calculator, datetime, echo).

### Added — Next.js dashboard (`src/`)
- Single-page landing at `/` with 8 sections: Overview, Architecture,
  Configs, Tokenizer, Training, Code browser, Ecosystem, Roadmap.
- Dedicated `/chat` route — live streaming chatbot with temperature / top_p
  / max_tokens sliders, memory + RAG toggles, markdown rendering.
- Live **tokenizer playground** backed by a real Python BPE mini-service
  (port 3500): encode text into colored token chips, train a fresh vocab
  on a custom corpus, watch the compression ratio update.
- **Training dashboard** with loss curves, LR schedule, perplexity, and
  checkpoint log (Recharts).
- **Code browser** that reads the real Python source from disk with syntax
  highlighting and line numbers.
- 5 API routes: `/api/chat` (streaming LLM), `/api/code` (file reader),
  `/api/training` (metrics), `/api/config` (catalog), `/api/tokenizer`
  (BPE proxy).
- Dark "AI lab" theme, fully responsive, sticky footer, custom logo.
- MIT license, CONTRIBUTING, CODE_OF_CONDUCT, CHANGELOG, GitHub issue/PR
  templates, CI workflow.

### Added — Mini-service (`mini-services/`)
- `tokenizer-service/` — zero-dependency Python HTTP server exposing the
  real BPE tokenizer (encode / decode / train / vocab / specials) over port
  3500, proxied through the Caddy gateway via `XTransformPort`.

[Unreleased]: https://github.com/ahmedmechraoui/myLLM/compare/v1.0.0...HEAD
[1.0.0]: https://github.com/ahmedmechraoui/myLLM/releases/tag/v1.0.0

— Ahmed Mechraoui
