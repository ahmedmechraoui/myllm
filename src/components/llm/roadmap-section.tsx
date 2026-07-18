"use client";

import { ROADMAP } from "@/lib/llm-data";
import { Section, SectionHead } from "./section";
import { Check, Circle, Loader2 } from "lucide-react";

const STATUS = {
  done: { label: "done", icon: Check, cls: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300", dot: "bg-emerald-400" },
  active: { label: "in progress", icon: Loader2, cls: "border-primary/40 bg-primary/10 text-primary", dot: "bg-primary animate-pulse" },
  next: { label: "next", icon: Circle, cls: "border-border/60 bg-secondary/30 text-muted-foreground", dot: "bg-muted-foreground/60" },
} as const;

export function RoadmapSection() {
  return (
    <Section id="roadmap">
      <SectionHead
        eyebrow="development roadmap"
        title={
          <>
            Six phases, <span className="text-gradient">shipped incrementally</span>
          </>
        }
        desc="The project is built phase by phase so each layer is independently runnable. Phases 1–5 are complete; Phase 6 (the ecosystem) is the current focus."
      />

      <div className="relative">
        {/* vertical line */}
        <div className="absolute left-[19px] top-2 bottom-2 w-px bg-gradient-to-b from-primary/40 via-border to-transparent sm:left-[23px]" />

        <div className="space-y-3">
          {ROADMAP.map((p) => {
            const s = STATUS[p.status];
            const Icon = s.icon;
            return (
              <div key={p.phase} className="relative pl-12 sm:pl-16">
                {/* node */}
                <span
                  className={`absolute left-0 top-1 grid h-10 w-10 place-items-center rounded-full border ${s.cls} sm:h-12 sm:w-12`}
                >
                  <Icon className={`h-4 w-4 sm:h-5 sm:w-5 ${p.status === "active" ? "animate-spin" : ""}`} />
                </span>

                <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur transition-all hover:border-primary/30 hover:bg-card/70">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs text-muted-foreground">Phase {p.phase}</span>
                    <h3 className="text-base font-semibold">{p.title}</h3>
                    <span className={`ml-auto rounded-full border px-2 py-0.5 text-[10px] font-medium ${s.cls}`}>
                      {s.label}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs text-muted-foreground">{p.summary}</p>

                  <div className="mt-3 grid gap-1.5 sm:grid-cols-2">
                    {p.items.map((it) => (
                      <div key={it} className="flex items-start gap-1.5 text-[11px] text-foreground/80">
                        <span className={`mt-1 h-1 w-1 shrink-0 rounded-full ${s.dot}`} />
                        {it}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* quickstart commands */}
      <div className="mt-8 grid gap-3 sm:grid-cols-2">
        <CmdCard
          title="Quickstart"
          lines={[
            "git clone myLLM && cd myLLM",
            "pip install -r requirements.txt",
            "python scripts/prepare_data.py",
            "python scripts/train_tokenizer.py --vocab_size 1000",
            "python scripts/train.py --config configs/small.yaml",
          ]}
        />
        <CmdCard
          title="Serve & chat"
          lines={[
            "python scripts/serve.py   # FastAPI @ :8000",
            "# or interactive REPL:",
            "python scripts/chat.py",
            "# fine-tune with LoRA:",
            "python scripts/finetune.py --config configs/finetune_lora.yaml",
          ]}
        />
      </div>
    </Section>
  );
}

function CmdCard({ title, lines }: { title: string; lines: string[] }) {
  return (
    <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
      <div className="mb-2 flex items-center gap-2">
        <span className="h-2 w-2 rounded-full bg-primary" />
        <h3 className="text-sm font-semibold">{title}</h3>
      </div>
      <pre className="overflow-x-auto font-mono text-[11px] leading-relaxed text-foreground/90 scrollbar-thin">
        {lines.map((l, i) => (
          <div key={i}>
            <span className="text-primary">$</span> {l}
          </div>
        ))}
      </pre>
    </div>
  );
}
