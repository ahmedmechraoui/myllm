"use client";

import { useState } from "react";
import { ARCH_COMPONENTS } from "@/lib/llm-data";
import type { ArchComponent } from "@/lib/llm-data";
import { Section, SectionHead } from "./section";
import { ArrowDown, FileCode2 } from "lucide-react";

const CATEGORY_STYLE: Record<ArchComponent["category"], { label: string; cls: string; dot: string }> = {
  embedding: { label: "embedding", cls: "border-cyan-500/40 bg-cyan-500/10 text-cyan-200", dot: "bg-cyan-400" },
  norm: { label: "norm", cls: "border-amber-500/40 bg-amber-500/10 text-amber-200", dot: "bg-amber-400" },
  attention: { label: "attention", cls: "border-violet-500/40 bg-violet-500/10 text-violet-200", dot: "bg-violet-400" },
  ffn: { label: "ffn", cls: "border-emerald-500/40 bg-emerald-500/10 text-emerald-200", dot: "bg-emerald-400" },
  block: { label: "block", cls: "border-rose-500/40 bg-rose-500/10 text-rose-200", dot: "bg-rose-400" },
  output: { label: "output", cls: "border-sky-500/40 bg-sky-500/10 text-sky-200", dot: "bg-sky-400" },
};

// the vertical flow of a single forward pass
const FLOW: { label: string; sub: string; cat: ArchComponent["category"]; compId?: string }[] = [
  { label: "Token ids", sub: "[B, T]", cat: "embedding" },
  { label: "Token Embedding Wₑ", sub: "+ optional RoPE base", cat: "embedding", compId: "tok-emb" },
  { label: "RoPE on Q,K", sub: "rotary rotation", cat: "embedding", compId: "rope" },
  { label: "RMSNorm (pre)", sub: "x / RMS(x) · γ", cat: "norm", compId: "rmsnorm" },
  { label: "Multi-Head Causal Attention", sub: "softmax(QKᵀ/√d)·V masked", cat: "attention", compId: "attn" },
  { label: "Residual add", sub: "x = x + Attn(…)", cat: "block", compId: "residual" },
  { label: "RMSNorm (pre)", sub: "before FFN", cat: "norm", compId: "rmsnorm" },
  { label: "SwiGLU FFN", sub: "(W₂ · SiLU(W₁x) ⊙ W₃x)", cat: "ffn", compId: "ffn" },
  { label: "Residual add", sub: "x = x + FFN(…)", cat: "block", compId: "residual" },
  { label: "Final RMSNorm", sub: "before head", cat: "norm", compId: "rmsnorm" },
  { label: "LM Head Wₒ (tied)", sub: "logits → softmax", cat: "output", compId: "lm-head" },
];

export function ArchitectureSection() {
  const [selected, setSelected] = useState<ArchComponent | null>(ARCH_COMPONENTS[3]);

  return (
    <Section id="architecture">
      <SectionHead
        eyebrow="model architecture"
        title={
          <>
            Decoder-only Transformer, <span className="text-gradient">explained</span>
          </>
        }
        desc="A modular GPT-style stack. Every block is its own class in myllm/model/, swappable and independently testable. Pre-norm keeps deep stacks stable; RoPE gives relative position without learned tables."
      />

      <div className="grid gap-6 lg:grid-cols-[0.85fr_1.15fr]">
        {/* left: flow diagram */}
        <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold">Forward pass</h3>
            <span className="rounded-full border border-border/60 px-2 py-0.5 font-mono text-[10px] text-muted-foreground">
              × n_layer
            </span>
          </div>
          <div className="space-y-1.5">
            {FLOW.map((step, i) => {
              const st = CATEGORY_STYLE[step.cat];
              return (
                <div key={i}>
                  <button
                    onClick={() => {
                      const c = ARCH_COMPONENTS.find((x) => x.id === step.compId);
                      if (c) setSelected(c);
                    }}
                    className={`flex w-full items-center gap-3 rounded-lg border ${st.cls} px-3 py-2 text-left text-xs transition-transform hover:scale-[1.01]`}
                  >
                    <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${st.dot}`} />
                    <span className="flex-1">
                      <span className="font-medium">{step.label}</span>
                      {step.sub && (
                        <span className="ml-2 font-mono text-[10px] opacity-70">{step.sub}</span>
                      )}
                    </span>
                    {step.compId && (
                      <span className="font-mono text-[9px] uppercase tracking-wider opacity-60">
                        ↖ details
                      </span>
                    )}
                  </button>
                  {i < FLOW.length - 1 && (
                    <div className="ml-[10px] flex h-3 items-center">
                      <ArrowDown className="h-3 w-3 text-muted-foreground/50" />
                    </div>
                  )}
                </div>
              );
            })}
          </div>
          <p className="mt-3 font-mono text-[10px] text-muted-foreground">
            The attention + ffn pair (steps 4–9) repeats <b>n_layer</b> times.
          </p>
        </div>

        {/* right: component detail + grid */}
        <div className="space-y-4">
          {selected && (
            <div className="rounded-xl border border-primary/30 bg-primary/5 p-4 glow-cyan">
              <div className="flex items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-lg font-bold text-primary">{selected.symbol}</span>
                    <h3 className="text-base font-semibold">{selected.name}</h3>
                  </div>
                  <p className="mt-2 text-sm text-muted-foreground">{selected.desc}</p>
                </div>
                <span
                  className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                    CATEGORY_STYLE[selected.category].cls
                  }`}
                >
                  {CATEGORY_STYLE[selected.category].label}
                </span>
              </div>
              {selected.formula && (
                <div className="mt-3 rounded-lg border border-border/60 bg-background/60 p-3">
                  <p className="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">formula</p>
                  <code className="font-mono text-sm text-primary">{selected.formula}</code>
                </div>
              )}
              <div className="mt-3 flex items-center gap-1.5 text-[11px] text-muted-foreground">
                <FileCode2 className="h-3.5 w-3.5" />
                <code className="font-mono">{selected.file}</code>
              </div>
            </div>
          )}

          <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
            {ARCH_COMPONENTS.map((c) => {
              const st = CATEGORY_STYLE[c.category];
              const isActive = selected?.id === c.id;
              return (
                <button
                  key={c.id}
                  onClick={() => setSelected(c)}
                  className={`group rounded-lg border p-3 text-left transition-all ${
                    isActive
                      ? "border-primary/50 bg-primary/10"
                      : "border-border/60 bg-card/40 hover:border-primary/30 hover:bg-card/70"
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-mono text-base font-bold text-foreground/90">{c.symbol}</span>
                    <span className={`h-1.5 w-1.5 rounded-full ${st.dot}`} />
                  </div>
                  <p className="mt-1 text-[11px] font-medium leading-tight">{c.name}</p>
                  <p className="mt-0.5 text-[9px] uppercase tracking-wider text-muted-foreground">
                    {st.label}
                  </p>
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </Section>
  );
}
