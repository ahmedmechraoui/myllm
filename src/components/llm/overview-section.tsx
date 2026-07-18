"use client";

import { ArrowRight, Boxes, Brain, Cpu, Layers, Sparkles, Terminal, Wrench } from "lucide-react";
import { Section } from "./section";

const STATS = [
  { label: "parameters", value: "10M–300M", sub: "tiny → base" },
  { label: "python LOC", value: "~6,200", sub: "documented" },
  { label: "files", value: "73", sub: "all runnable" },
  { label: "phases", value: "6 / 6", sub: "roadmap done" },
];

const PILLARS = [
  { icon: Layers, title: "Decoder-only Transformer", desc: "RoPE · RMSNorm · SwiGLU · causal attention · KV-cache" },
  { icon: Boxes, title: "Byte-level BPE", desc: "Trained from scratch · encode / decode · special tokens" },
  { icon: Cpu, title: "Pro Trainer", desc: "AdamW · cosine LR · AMP · grad accum · checkpoints" },
  { icon: Brain, title: "Personal Assistant", desc: "Memory · RAG · tool calling · plugins" },
];

export function OverviewSection() {
  return (
    <Section id="overview" className="relative overflow-hidden pt-10 sm:pt-16">
      {/* grid background */}
      <div className="pointer-events-none absolute inset-0 grid-bg opacity-60" aria-hidden />
      <div className="pointer-events-none absolute -left-32 top-10 h-72 w-72 rounded-full bg-primary/20 blur-3xl" aria-hidden />
      <div className="pointer-events-none absolute -right-24 top-32 h-72 w-72 rounded-full bg-accent/20 blur-3xl" aria-hidden />

      <div className="relative grid gap-10 lg:grid-cols-[1.05fr_0.95fr] lg:items-center">
        {/* left: copy */}
        <div>
          <div className="inline-flex items-center gap-2 rounded-full border border-primary/30 bg-primary/10 px-3 py-1 text-xs font-medium text-primary">
            <Sparkles className="h-3.5 w-3.5" />
            Build your own LLM — from scratch
          </div>

          <h1 className="mt-4 text-4xl font-extrabold leading-[1.05] tracking-tight sm:text-5xl lg:text-6xl">
            A complete small{" "}
            <span className="text-gradient">LLM ecosystem</span>
            <br />
            you can train at home.
          </h1>

          <p className="mt-5 max-w-xl text-base text-muted-foreground sm:text-lg">
            <span className="font-mono text-foreground/90">myLLM</span> is a production-quality,
            open-source project: a decoder-only Transformer with RoPE &amp; SwiGLU, a byte-level
            BPE tokenizer, a full training pipeline, an inference engine with sampling, LoRA
            fine-tuning, and a personal-assistant layer with memory, RAG, tools &amp; plugins.
          </p>

          <div className="mt-6 flex flex-wrap items-center gap-3">
            <a
              href="#playground"
              className="group inline-flex h-11 items-center gap-2 rounded-lg bg-primary px-5 text-sm font-semibold text-primary-foreground transition-all hover:glow-cyan"
            >
              <Terminal className="h-4 w-4" />
              Try the playground
              <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
            </a>
            <a
              href="#architecture"
              className="inline-flex h-11 items-center gap-2 rounded-lg border border-border bg-secondary/40 px-5 text-sm font-semibold text-foreground hover:bg-secondary transition-colors"
            >
              <Layers className="h-4 w-4" />
              Explore architecture
            </a>
          </div>

          {/* stats */}
          <dl className="mt-8 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {STATS.map((s) => (
              <div
                key={s.label}
                className="rounded-lg border border-border/60 bg-card/40 p-3 backdrop-blur"
              >
                <dt className="text-[11px] uppercase tracking-wide text-muted-foreground">
                  {s.label}
                </dt>
                <dd className="mt-0.5 font-mono text-lg font-bold text-foreground">{s.value}</dd>
                <dd className="text-[10px] text-muted-foreground/80">{s.sub}</dd>
              </div>
            ))}
          </dl>
        </div>

        {/* right: terminal / model card */}
        <div className="relative">
          <div className="rounded-xl border border-border/70 bg-card/60 p-1 shadow-2xl backdrop-blur glow-violet">
            <div className="flex items-center gap-1.5 border-b border-border/60 px-3 py-2">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-500/80" />
              <span className="h-2.5 w-2.5 rounded-full bg-amber-500/80" />
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-500/80" />
              <span className="ml-2 font-mono text-[11px] text-muted-foreground">
                ~/myLLM ▸ python scripts/train.py --config configs/small.yaml
              </span>
            </div>
            <pre className="overflow-x-auto p-4 font-mono text-[12px] leading-relaxed text-foreground/90 scrollbar-thin">
{`[myLLM] config=small  device=cuda  dtype=bfloat16
[myLLM] model: n_layer=6 n_head=6 n_embd=384
[myLLM] params: 49.7M  (tie_emb=True)
[myLLM] dataset: tiny-shakespeare  tokens=1.06M
[myLLM] tokenizer: bpe  vocab=1000
─────────────────────────────────────────────
step  1600 | loss 2.412 | val 2.831 | ppl 16.97
step  3200 | loss 1.803 | val 2.184 | ppl  8.88
step  4800 | loss 1.524 | val 1.901 | ppl  6.69
step  6400 | loss 1.402 | val 1.782 | ppl  5.94
step  8000 | loss 1.338 | val 1.721 | ppl  5.59
step  9600 | loss 1.301 | val 1.688 | ppl  5.41 ▸ best
─────────────────────────────────────────────
✓ saved checkpoints/small/ckpt-09600.pt`}
              <span className="animate-blink">▍</span>
            </pre>
          </div>

          {/* floating mini-cards */}
          <div className="absolute -bottom-5 -left-5 hidden rounded-lg border border-border/70 bg-card/80 p-3 shadow-xl backdrop-blur sm:block animate-float">
            <div className="flex items-center gap-2">
              <span className="grid h-7 w-7 place-items-center rounded-md bg-emerald-500/15 ring-1 ring-emerald-500/30">
                <Brain className="h-3.5 w-3.5 text-emerald-300" />
              </span>
              <div className="leading-tight">
                <p className="text-[11px] font-semibold">memory</p>
                <p className="text-[10px] text-muted-foreground">sqlite · long-term</p>
              </div>
            </div>
          </div>
          <div
            className="absolute -top-4 -right-3 hidden rounded-lg border border-border/70 bg-card/80 p-3 shadow-xl backdrop-blur sm:block animate-float"
            style={{ animationDelay: "1.5s" }}
          >
            <div className="flex items-center gap-2">
              <span className="grid h-7 w-7 place-items-center rounded-md bg-violet-500/15 ring-1 ring-violet-500/30">
                <Wrench className="h-3.5 w-3.5 text-violet-300" />
              </span>
              <div className="leading-tight">
                <p className="text-[11px] font-semibold">tools</p>
                <p className="text-[10px] text-muted-foreground">3 plugins · 6 tools</p>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* pillars */}
      <div className="relative mt-14 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {PILLARS.map((p) => (
          <div
            key={p.title}
            className="group rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur transition-all hover:border-primary/40 hover:bg-card/70"
          >
            <span className="grid h-9 w-9 place-items-center rounded-lg bg-primary/10 ring-1 ring-primary/20 transition-colors group-hover:bg-primary/20">
              <p.icon className="h-4.5 w-4.5 text-primary" />
            </span>
            <h3 className="mt-3 text-sm font-semibold">{p.title}</h3>
            <p className="mt-1 font-mono text-[11px] leading-relaxed text-muted-foreground">
              {p.desc}
            </p>
          </div>
        ))}
      </div>
    </Section>
  );
}
