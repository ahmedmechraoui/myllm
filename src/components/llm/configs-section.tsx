"use client";

import { useState } from "react";
import { MODEL_CONFIGS, HARDWARE_TIERS } from "@/lib/llm-data";
import type { ModelConfig } from "@/lib/llm-data";
import { Section, SectionHead } from "./section";
import { Cpu, MemoryStick, Server, Zap } from "lucide-react";

export function ConfigsSection() {
  const [active, setActive] = useState<ModelConfig>(MODEL_CONFIGS[1]);

  return (
    <Section id="configs">
      <SectionHead
        eyebrow="model configs & hardware"
        title={
          <>
            Pick a size, <span className="text-gradient">see the cost</span>
          </>
        }
        desc="Five YAML presets ship under configs/. Each scales the same architecture up. The numbers below are realistic memory budgets for training (with AdamW state + activations) and inference (weights only, bf16)."
      />

      <div className="grid gap-4 lg:grid-cols-[0.9fr_1.1fr]">
        {/* config picker */}
        <div className="space-y-2.5">
          {MODEL_CONFIGS.map((c) => {
            const isActive = active.id === c.id;
            return (
              <button
                key={c.id}
                onClick={() => setActive(c)}
                className={`w-full rounded-xl border bg-gradient-to-br p-4 text-left transition-all ${
                  isActive
                    ? `${c.accent} ring-1 ring-primary/40`
                    : "border-border/60 bg-card/40 hover:bg-card/70"
                }`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-xl font-bold">{c.name}</span>
                    <span className="rounded-full border border-border/60 px-2 py-0.5 text-[10px] font-mono text-muted-foreground">
                      configs/{c.id}.yaml
                    </span>
                  </div>
                  <span className="font-mono text-lg font-bold text-primary">{c.params}</span>
                </div>
                <p className="mt-1 text-xs text-muted-foreground">{c.target}</p>
                <div className="mt-3 grid grid-cols-4 gap-2 font-mono text-[11px]">
                  <Spec label="layers" value={c.nLayer} />
                  <Spec label="heads" value={c.nHead} />
                  <Spec label="d_model" value={c.nEmbd} />
                  <Spec label="ctx" value={c.context} />
                </div>
              </button>
            );
          })}
        </div>

        {/* detail */}
        <div className="space-y-4">
          <div className="rounded-xl border border-border/60 bg-card/40 p-5 backdrop-blur">
            <div className="flex items-center justify-between">
              <h3 className="text-base font-semibold">
                {active.name} configuration
                <span className="ml-2 font-mono text-sm text-primary">{active.params}</span>
              </h3>
              <span className="rounded-md border border-primary/30 bg-primary/10 px-2 py-0.5 text-[10px] font-mono text-primary">
                {active.id}.yaml
              </span>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3">
              <Metric icon={Cpu} label="n_layer" value={active.nLayer} />
              <Metric icon={Cpu} label="n_head" value={active.nHead} />
              <Metric icon={MemoryStick} label="n_embd" value={active.nEmbd} />
              <Metric icon={MemoryStick} label="block_size" value={active.blockSize} />
              <Metric icon={Zap} label="vocab_size" value={active.vocabSize} />
              <Metric icon={Zap} label="context" value={active.context} />
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-3">
                <p className="text-[10px] uppercase tracking-wide text-emerald-300/80">train (bf16)</p>
                <p className="mt-0.5 font-mono text-lg font-bold text-emerald-200">{active.ramTrain}</p>
                <p className="text-[10px] text-muted-foreground">AdamW state + activations</p>
              </div>
              <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-3">
                <p className="text-[10px] uppercase tracking-wide text-cyan-300/80">inference</p>
                <p className="mt-0.5 font-mono text-lg font-bold text-cyan-200">{active.ramInfer}</p>
                <p className="text-[10px] text-muted-foreground">weights only</p>
              </div>
            </div>

            <div className="mt-4 rounded-lg border border-border/60 bg-background/40 p-3">
              <p className="text-[10px] uppercase tracking-wide text-muted-foreground">example run</p>
              <code className="mt-1 block font-mono text-xs text-primary">
                $ python scripts/train.py --config configs/{active.id}.yaml --device auto
              </code>
            </div>
          </div>

          {/* hardware table */}
          <div className="rounded-xl border border-border/60 bg-card/40 backdrop-blur">
            <div className="flex items-center gap-2 border-b border-border/60 px-4 py-2.5">
              <Server className="h-4 w-4 text-primary" />
              <h3 className="text-sm font-semibold">Hardware budget guide</h3>
            </div>
            <div className="overflow-x-auto scrollbar-thin">
              <table className="w-full text-left text-xs">
                <thead className="text-[10px] uppercase tracking-wide text-muted-foreground">
                  <tr className="border-b border-border/60">
                    <th className="px-4 py-2 font-medium">Device</th>
                    <th className="px-3 py-2 font-medium">RAM</th>
                    <th className="px-3 py-2 font-medium">Train</th>
                    <th className="px-3 py-2 font-medium">Infer</th>
                    <th className="px-3 py-2 font-medium">Dtype</th>
                  </tr>
                </thead>
                <tbody>
                  {HARDWARE_TIERS.map((h) => (
                    <tr key={h.device} className="border-b border-border/40 last:border-0 hover:bg-secondary/30">
                      <td className="px-4 py-2">
                        <p className="font-medium text-foreground">{h.device}</p>
                        <p className="text-[10px] text-muted-foreground">{h.notes}</p>
                      </td>
                      <td className="px-3 py-2 font-mono text-muted-foreground">{h.ram}</td>
                      <td className="px-3 py-2 font-mono text-emerald-300">{h.maxParamsTrain}</td>
                      <td className="px-3 py-2 font-mono text-cyan-300">{h.maxParamsInfer}</td>
                      <td className="px-3 py-2 font-mono text-[10px] text-muted-foreground">{h.dtype}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </Section>
  );
}

function Spec({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-md border border-border/50 bg-background/40 px-2 py-1.5">
      <p className="text-[9px] uppercase tracking-wide text-muted-foreground">{label}</p>
      <p className="font-mono text-sm font-semibold">{value}</p>
    </div>
  );
}

function Metric({
  icon: Icon,
  label,
  value,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  value: string | number;
}) {
  return (
    <div className="rounded-lg border border-border/60 bg-background/40 p-3">
      <div className="flex items-center gap-1.5 text-muted-foreground">
        <Icon className="h-3.5 w-3.5" />
        <span className="text-[10px] uppercase tracking-wide">{label}</span>
      </div>
      <p className="mt-1 font-mono text-lg font-bold">{value}</p>
    </div>
  );
}
