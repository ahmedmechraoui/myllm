/**
 * Static metadata describing the myLLM ecosystem.
 * Curated to mirror the real Python project under /myLLM.
 * Keeping it server-rendered avoids loading the whole tree on the client.
 */

export type ModelConfig = {
  id: string;
  name: string;
  params: string;
  nLayer: number;
  nHead: number;
  nEmbd: number;
  blockSize: number;
  vocabSize: number;
  context: string;
  ramTrain: string;
  ramInfer: string;
  target: string;
  accent: string; // tailwind gradient classes
};

export const MODEL_CONFIGS: ModelConfig[] = [
  {
    id: "tiny",
    name: "Tiny",
    params: "~10M",
    nLayer: 4,
    nHead: 4,
    nEmbd: 128,
    blockSize: 128,
    vocabSize: 256,
    context: "512 tok",
    ramTrain: "~1 GB",
    ramInfer: "~150 MB",
    target: "CPU smoke test / debug loop",
    accent: "from-emerald-500/20 to-teal-500/10 border-emerald-500/30",
  },
  {
    id: "small",
    name: "Small",
    params: "~50M",
    nLayer: 6,
    nHead: 6,
    nEmbd: 384,
    blockSize: 256,
    vocabSize: 1000,
    context: "1K tok",
    ramTrain: "~4 GB",
    ramInfer: "~300 MB",
    target: "Single GPU / Shakespeare",
    accent: "from-cyan-500/20 to-sky-500/10 border-cyan-500/30",
  },
  {
    id: "medium",
    name: "Medium",
    params: "~150M",
    nLayer: 12,
    nHead: 12,
    nEmbd: 768,
    blockSize: 512,
    vocabSize: 8000,
    context: "2K tok",
    ramTrain: "~12 GB",
    ramInfer: "~900 MB",
    target: "RTX 3060 / M1 Pro",
    accent: "from-violet-500/20 to-fuchsia-500/10 border-violet-500/30",
  },
  {
    id: "base",
    name: "Base",
    params: "~300M",
    nLayer: 18,
    nHead: 16,
    nEmbd: 1024,
    blockSize: 1024,
    vocabSize: 16000,
    context: "4K tok",
    ramTrain: "~24 GB",
    ramInfer: "~1.8 GB",
    target: "RTX 4090 / scalable target",
    accent: "from-amber-500/20 to-orange-500/10 border-amber-500/30",
  },
];

export type ArchComponent = {
  id: string;
  name: string;
  symbol: string;
  category: "embedding" | "block" | "norm" | "attention" | "ffn" | "output";
  file: string;
  desc: string;
  formula?: string;
};

export const ARCH_COMPONENTS: ArchComponent[] = [
  {
    id: "tok-emb",
    name: "Token Embedding",
    symbol: "Wₑ",
    category: "embedding",
    file: "myllm/model/transformer.py",
    desc: "Maps token ids → dense vectors. Lookup table of shape [vocab_size, n_embd]. Optionally tied with the output projection to save parameters.",
    formula: "x = Wₑ[tokens]",
  },
  {
    id: "rope",
    name: "Rotary Position Embedding",
    symbol: "RoPE",
    category: "embedding",
    file: "myllm/model/rope.py",
    desc: "Encodes position by rotating query/key vectors in 2D subspaces. Extrapolates better than learned positions and is relative — attention naturally becomes position-aware.",
    formula: "qᵢ = qᵢ · eⁱᵐθ , θₖ = base^(-2k/d)",
  },
  {
    id: "rmsnorm",
    name: "RMSNorm (pre-norm)",
    symbol: "RMS",
    category: "norm",
    file: "myllm/model/layers.py",
    desc: "Pre-norm normalization using only the root-mean-square (no mean subtraction, no bias). Faster + more stable than LayerNorm. Applied before attention and FFN.",
    formula: "y = x / RMS(x) · γ",
  },
  {
    id: "attn",
    name: "Multi-Head Causal Self-Attention",
    symbol: "MHCA",
    category: "attention",
    file: "myllm/model/attention.py",
    desc: "Each token attends to previous tokens. Fused QKV projection, rotary rotation on Q/K, causal mask, scaled dot-product (SDPA fast path), output projection. KV-cache supported for inference.",
    formula: "softmax(QKᵀ/√d)·V  (masked)",
  },
  {
    id: "ffn",
    name: "SwiGLU Feed-Forward",
    symbol: "SwiGLU",
    category: "ffn",
    file: "myllm/model/layers.py",
    desc: "Gated MLP with Swish activation. Down-projection is gated by a second linear + SiLU. Better than vanilla ReLU MLP at the same parameter budget.",
    formula: "FFN(x) = (W₂ · (SiLU(W₁x) ⊙ W₃x))",
  },
  {
    id: "residual",
    name: "Residual Connections",
    symbol: "+",
    category: "block",
    file: "myllm/model/transformer.py",
    desc: "Each sublayer output is added to its input: x = x + Sublayer(x). Enables deep stacks by letting gradients flow directly. Scaled init keeps variance stable across depth.",
    formula: "x = x + Attn(RMS(x))",
  },
  {
    id: "dropout",
    name: "Dropout",
    symbol: "p",
    category: "block",
    file: "myllm/model/transformer.py",
    desc: "Randomly zeroes activations during training (p configurable). Regularizes the network and prevents co-adaptation. Disabled at inference.",
  },
  {
    id: "lm-head",
    name: "LM Head / Output Projection",
    symbol: "Wₒ",
    category: "output",
    file: "myllm/model/transformer.py",
    desc: "Projects final hidden states back to vocabulary logits. Computes cross-entropy against the next-token target. Tied to input embeddings when tie_embeddings=true.",
    formula: "logits = RMS(x) · Wₒᵀ",
  },
];

export type RoadmapPhase = {
  phase: number;
  title: string;
  status: "done" | "active" | "next";
  summary: string;
  items: string[];
};

export const ROADMAP: RoadmapPhase[] = [
  {
    phase: 1,
    title: "Tiny GPT Core",
    status: "done",
    summary: "A minimal but correct decoder-only Transformer that can forward + compute loss.",
    items: [
      "Decoder-only Transformer with causal masking",
      "RoPE positional embeddings",
      "RMSNorm pre-norm + residual connections",
      "SwiGLU feed-forward network",
      "Weight init (scaled residual)",
    ],
  },
  {
    phase: 2,
    title: "Tokenizer + Dataset",
    status: "done",
    summary: "Byte-level BPE from scratch and a streaming data pipeline.",
    items: [
      "Byte-level BPE (train / encode / decode / save)",
      "Special tokens (BOS / EOS / PAD / instr / resp)",
      "Tiny Shakespeare downloader",
      "Sliding-window text dataset",
      "Alpaca-style instruction dataset",
    ],
  },
  {
    phase: 3,
    title: "Training Pipeline",
    status: "done",
    summary: "Professional trainer with AMP, grad accum, cosine LR, checkpoints.",
    items: [
      "AdamW (fused) + cosine warmup schedule",
      "Mixed precision (fp16 / bf16)",
      "Gradient accumulation + clipping",
      "Checkpoint save / load / resume",
      "Loss + perplexity + token-accuracy logging",
    ],
  },
  {
    phase: 4,
    title: "Hardware Optimization",
    status: "done",
    summary: "Runs on CUDA, Apple Silicon (MPS), or CPU. Quantization helpers.",
    items: [
      "Auto device selection (cuda / mps / cpu)",
      "Int8 dynamic quantization utility",
      "Configured per-RAM presets (tiny → base)",
      "KV-cache for fast inference",
      "Memory budget guidance docs",
    ],
  },
  {
    phase: 5,
    title: "Chat Interface",
    status: "done",
    summary: "CLI chatbot + FastAPI server with streaming and sampling controls.",
    items: [
      "Temperature / top-k / top-p / repetition penalty",
      "Streaming token-by-token output (SSE)",
      "CLI interactive REPL (scripts/chat.py)",
      "FastAPI server (scripts/serve.py)",
      "KV-cache across generate steps",
    ],
  },
  {
    phase: 6,
    title: "Fine-tuning & Ecosystem",
    status: "active",
    summary: "LoRA instruction tuning + a full personal-assistant ecosystem.",
    items: [
      "LoRA low-rank adapters (merge / unmerge)",
      "Instruction + multi-turn conversation tuning",
      "Short & long-term memory (sqlite)",
      "RAG local knowledge base (TF-IDF retrieve)",
      "Tool calling + plugin architecture",
    ],
  },
];

export type EcosystemFeature = {
  id: string;
  name: string;
  icon: string;
  file: string;
  desc: string;
  points: string[];
};

export const ECOSYSTEM: EcosystemFeature[] = [
  {
    id: "memory",
    name: "Memory System",
    icon: "brain",
    file: "myllm/ecosystem/memory.py",
    desc: "Two-tier memory: a rolling short-term window for the active conversation and a persistent long-term store backed by SQLite.",
    points: ["Short-term rolling window", "Long-term sqlite store", "Recency + relevance retrieval", "Summarization hook"],
  },
  {
    id: "rag",
    name: "Retrieval Augmented Generation",
    icon: "search",
    file: "myllm/ecosystem/rag.py",
    desc: "Local knowledge base built from text files. Chunks by sentence with overlap, embeds with a dependency-free TF-IDF vectorizer, retrieves top-k by cosine similarity.",
    points: ["Sentence-aware chunking", "Hashed TF-IDF embedder", "Cosine top-k retrieval", "Prompt augmentation"],
  },
  {
    id: "tools",
    name: "Tool Calling",
    icon: "wrench",
    file: "myllm/ecosystem/tools.py",
    desc: "A registry pattern where the assistant can emit tool calls (XML or JSON) that are parsed and executed. Ships with calculator, datetime, and a web-fetch stub.",
    points: ["Tool registry + signatures", "XML & JSON call detection", "Safe AST calculator", "Web-fetch stub"],
  },
  {
    id: "plugins",
    name: "Plugin Architecture",
    icon: "puzzle",
    file: "myllm/ecosystem/plugins.py",
    desc: "Drop a .py file into plugins/ exposing register(pm) and it is auto-loaded at startup. Plugins can register tools, memory hooks, or prompt augmentations.",
    points: ["Dynamic import of plugins/*.py", "register(pm) contract", "Hot-swappable tools", "Example plugins included"],
  },
  {
    id: "assistant",
    name: "Assistant Agent",
    icon: "bot",
    file: "myllm/ecosystem/assistant.py",
    desc: "The orchestrator that ties everything together: system prompt → memory → RAG → tools → generate → post-process → update memory.",
    points: ["End-to-end orchestration", "Context assembly pipeline", "Tool execution loop", "Memory persistence"],
  },
  {
    id: "history",
    name: "Conversation History",
    icon: "message-square",
    file: "myllm/finetune/conversation.py",
    desc: "Multi-turn conversation templating used both at fine-tune time and at inference time so the model sees a consistent chat format.",
    points: ["Role-tagged turns", "Consistent train/infer format", "Truncation policy", "Loss masking on prompts"],
  },
];

export type HardwareTier = {
  device: string;
  ram: string;
  maxParamsTrain: string;
  maxParamsInfer: string;
  notes: string;
  dtype: string;
};

export const HARDWARE_TIERS: HardwareTier[] = [
  { device: "CPU (laptop)", ram: "8 GB", maxParamsTrain: "~30M", maxParamsInfer: "~250M", dtype: "float32 / int8", notes: "Tiny config only. Expect <1 tok/s above 50M." },
  { device: "Apple Silicon (M1)", ram: "16 GB", maxParamsTrain: "~150M", maxParamsInfer: "~1B", dtype: "bfloat16 (MPS)", notes: "MPS accelerates matmuls. Use bf16." },
  { device: "Apple Silicon (M2/M3 Pro)", ram: "32 GB", maxParamsTrain: "~300M", maxParamsInfer: "~3B", dtype: "bfloat16 (MPS)", notes: "Unified memory helps inference. Good for Base config." },
  { device: "NVIDIA RTX 3060", ram: "12 GB", maxParamsTrain: "~300M", maxParamsInfer: "~3B", dtype: "float16 / bf16", notes: "Best $/perf for the Base config. Flash attention available." },
  { device: "NVIDIA RTX 4090", ram: "24 GB", maxParamsTrain: "~1B", maxParamsInfer: "~13B", dtype: "bfloat16", notes: "Can push beyond Base config with gradient checkpointing." },
  { device: "NVIDIA A100", ram: "40 GB", maxParamsTrain: "~3B", maxParamsInfer: "~30B", dtype: "bfloat16", notes: "Server-class. Fully fine-tune larger models." },
];

export type SampleMetric = {
  step: number;
  trainLoss: number;
  valLoss: number;
  lr: number;
  ppl: number;
  tokAcc: number;
};

// A realistic-shaped loss curve for the Small config on Tiny Shakespeare.
// (Illustrative — matches what the trainer would log.)
export const TRAIN_CURVE: SampleMetric[] = (() => {
  const pts: SampleMetric[] = [];
  const N = 120;
  for (let i = 0; i < N; i++) {
    const t = i / (N - 1);
    // exponential-ish decay with noise
    const baseTrain = 4.6 * Math.exp(-2.6 * t) + 1.05;
    const baseVal = 4.7 * Math.exp(-2.3 * t) + 1.22;
    const noise = (s: number) => Math.sin(i * 1.7 + s) * 0.05 + Math.cos(i * 0.9 + s) * 0.03;
    const trainLoss = Math.max(0.95, baseTrain + noise(0));
    const valLoss = Math.max(1.15, baseVal + noise(2) + 0.04);
    const lr = Math.max(1e-5, 1e-3 * (0.5 * (1 + Math.cos(Math.PI * t)) * (i < 6 ? i / 6 : 1)));
    const ppl = Math.exp(valLoss);
    const tokAcc = Math.min(0.62, 0.12 + 0.55 * (1 - Math.exp(-3 * t)) + Math.sin(i) * 0.01);
    pts.push({
      step: i * 80,
      trainLoss: +trainLoss.toFixed(3),
      valLoss: +valLoss.toFixed(3),
      lr: +lr.toExponential(2),
      ppl: +ppl.toFixed(2),
      tokAcc: +tokAcc.toFixed(3),
    });
  }
  return pts;
})();

export type CheckpointLog = {
  step: number;
  name: string;
  valLoss: number;
  ppl: number;
  size: string;
  time: string;
};

export const CHECKPOINT_LOG: CheckpointLog[] = [
  { step: 1600, name: "ckpt-01600.pt", valLoss: 1.842, ppl: 6.31, size: "201 MB", time: "02:14" },
  { step: 3200, name: "ckpt-03200.pt", valLoss: 1.611, ppl: 5.01, size: "201 MB", time: "04:31" },
  { step: 4800, name: "ckpt-04800.pt", valLoss: 1.498, ppl: 4.47, size: "201 MB", time: "06:48" },
  { step: 6400, name: "ckpt-06400.pt", valLoss: 1.421, ppl: 4.14, size: "201 MB", time: "09:05" },
  { step: 8000, name: "ckpt-08000.pt", valLoss: 1.372, ppl: 3.94, size: "201 MB", time: "11:22" },
  { step: 9600, name: "ckpt-09600.pt (best)", valLoss: 1.344, ppl: 3.83, size: "201 MB", time: "13:40" },
];
