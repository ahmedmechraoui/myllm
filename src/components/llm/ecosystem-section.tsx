"use client";

import { ECOSYSTEM } from "@/lib/llm-data";
import { Section, SectionHead } from "./section";
import {
  Bot,
  Brain,
  FileCode2,
  MessageSquare,
  Puzzle,
  Search,
  Wrench,
  Database,
  Zap,
} from "lucide-react";

const ICONS: Record<string, React.ComponentType<{ className?: string }>> = {
  brain: Brain,
  search: Search,
  wrench: Wrench,
  puzzle: Puzzle,
  bot: Bot,
  "message-square": MessageSquare,
};

export function EcosystemSection() {
  return (
    <Section id="ecosystem">
      <SectionHead
        eyebrow="personal assistant ecosystem"
        title={
          <>
            Not just a neural net — an <span className="text-gradient">AI ecosystem</span>
          </>
        }
        desc="myllm/ecosystem/ wraps the transformer in the things that make it feel like a personal assistant: persistent memory, a local knowledge base, tool calling, and a plugin loader. The AssistantAgent orchestrates them end-to-end."
      />

      {/* orchestrator flow */}
      <div className="mb-6 rounded-xl border border-border/60 bg-card/40 p-5 backdrop-blur">
        <div className="mb-4 flex items-center gap-2">
          <Bot className="h-4 w-4 text-primary" />
          <h3 className="text-sm font-semibold">AssistantAgent pipeline</h3>
          <span className="ml-auto rounded border border-border/60 px-2 py-0.5 font-mono text-[10px] text-muted-foreground">
            myllm/ecosystem/assistant.py
          </span>
        </div>
        <div className="flex flex-wrap items-stretch gap-2">
          {[
            { label: "system prompt", icon: Zap, color: "text-amber-300" },
            { label: "memory retrieve", icon: Brain, color: "text-emerald-300" },
            { label: "rag retrieve", icon: Search, color: "text-violet-300" },
            { label: "tools available", icon: Wrench, color: "text-cyan-300" },
            { label: "model.generate", icon: Bot, color: "text-primary" },
            { label: "execute tools", icon: Puzzle, color: "text-rose-300" },
            { label: "update memory", icon: Database, color: "text-emerald-300" },
          ].map((s, i, arr) => {
            const Icon = s.icon;
            return (
              <div key={s.label} className="flex items-center gap-2">
                <div className="flex items-center gap-2 rounded-lg border border-border/60 bg-background/40 px-3 py-2">
                  <Icon className={`h-3.5 w-3.5 ${s.color}`} />
                  <span className="font-mono text-[11px]">{s.label}</span>
                </div>
                {i < arr.length - 1 && <span className="text-muted-foreground/40">→</span>}
              </div>
            );
          })}
        </div>
      </div>

      {/* feature cards */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {ECOSYSTEM.map((f) => {
          const Icon = ICONS[f.icon] ?? Bot;
          return (
            <div
              key={f.id}
              className="group flex flex-col rounded-xl border border-border/60 bg-card/40 p-5 backdrop-blur transition-all hover:border-primary/40 hover:bg-card/70"
            >
              <div className="flex items-center justify-between">
                <span className="grid h-10 w-10 place-items-center rounded-lg bg-primary/10 ring-1 ring-primary/20 transition-colors group-hover:bg-primary/20">
                  <Icon className="h-5 w-5 text-primary" />
                </span>
                <a
                  href={`#code`}
                  onClick={(e) => {
                    e.preventDefault();
                    // hint the code browser
                    const evt = new CustomEvent("open-code", { detail: f.file });
                    window.dispatchEvent(evt);
                    document.getElementById("code")?.scrollIntoView({ behavior: "smooth" });
                  }}
                  className="inline-flex items-center gap-1 text-[10px] text-muted-foreground hover:text-primary"
                >
                  <FileCode2 className="h-3 w-3" />
                  <code className="font-mono">{f.file}</code>
                </a>
              </div>
              <h3 className="mt-3 text-base font-semibold">{f.name}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">{f.desc}</p>
              <ul className="mt-3 space-y-1.5">
                {f.points.map((p) => (
                  <li key={p} className="flex items-start gap-1.5 text-[11px] text-foreground/80">
                    <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-primary" />
                    {p}
                  </li>
                ))}
              </ul>
            </div>
          );
        })}
      </div>
    </Section>
  );
}
