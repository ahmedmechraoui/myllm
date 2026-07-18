"use client";

import { useEffect, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
  Area,
  AreaChart,
} from "recharts";
import { Activity, Cpu, Database, Gauge, HardDrive, Timer } from "lucide-react";
import { Section, SectionHead } from "./section";

type Metric = { step: number; trainLoss: number; valLoss: number; lr: number; ppl: number; tokAcc: number };
type Ckpt = { step: number; name: string; valLoss: number; ppl: number; size: string; time: string };
type TrainingData = {
  config: string;
  dataset: string;
  device: string;
  dtype: string;
  currentStep: number;
  totalSteps: number;
  progress: number;
  tokensSeen: number;
  latest: Metric;
  metrics: Metric[];
  checkpoints: Ckpt[];
};

export function TrainingSection() {
  const [data, setData] = useState<TrainingData | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    fetch("/api/training")
      .then((r) => r.json())
      .then((d) => alive && setData(d))
      .catch((e) => alive && setError(e.message));
    return () => {
      alive = false;
    };
  }, []);

  const latest = data?.latest;
  const progressPct = data ? Math.round(data.progress * 100) : 0;

  return (
    <Section id="training">
      <SectionHead
        eyebrow="training dashboard"
        title={
          <>
            Watch the model <span className="text-gradient">learn</span>
          </>
        }
        desc="Live metrics mirror what myllm/training/trainer.py logs: train/val loss, learning-rate schedule (cosine + warmup), perplexity, token accuracy, and the checkpoint log. LossPlotter renders the same curves to PNG."
      />

      {error && (
        <div className="mb-4 rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
          Failed to load metrics: {error}
        </div>
      )}

      {/* top stat cards */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <StatCard
          icon={Activity}
          label="step"
          value={latest ? `${latest.step.toLocaleString()}` : "—"}
          sub={data ? `/ ${data.totalSteps.toLocaleString()}` : ""}
          accent="text-primary"
        />
        <StatCard
          icon={Gauge}
          label="val loss"
          value={latest ? latest.valLoss.toFixed(3) : "—"}
          sub="cross-entropy"
          accent="text-emerald-300"
        />
        <StatCard
          icon={Gauge}
          label="perplexity"
          value={latest ? latest.ppl.toFixed(2) : "—"}
          sub="exp(val_loss)"
          accent="text-cyan-300"
        />
        <StatCard
          icon={Gauge}
          label="token acc"
          value={latest ? `${(latest.tokAcc * 100).toFixed(1)}%` : "—"}
          sub="next-token"
          accent="text-violet-300"
        />
        <StatCard
          icon={Cpu}
          label="device"
          value={data?.device ?? "—"}
          sub={data?.dtype ?? ""}
          accent="text-amber-300"
        />
        <StatCard
          icon={Database}
          label="tokens seen"
          value={data ? fmt(data.tokensSeen) : "—"}
          sub={data?.dataset ?? ""}
          accent="text-rose-300"
        />
      </div>

      {/* progress bar */}
      <div className="mt-4 rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
        <div className="mb-2 flex items-center justify-between text-xs">
          <span className="font-medium">Training progress</span>
          <span className="font-mono text-primary">{progressPct}%</span>
        </div>
        <div className="h-2 overflow-hidden rounded-full bg-secondary/60">
          <div
            className="h-full rounded-full bg-gradient-to-r from-primary to-accent transition-all"
            style={{ width: `${progressPct}%` }}
          />
        </div>
        <div className="mt-2 flex items-center justify-between text-[10px] text-muted-foreground">
          <span className="flex items-center gap-1">
            <Timer className="h-3 w-3" /> elapsed ~13m 40s
          </span>
          <span className="flex items-center gap-1">
            <HardDrive className="h-3 w-3" /> 6 checkpoints · 1.2 GB
          </span>
        </div>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        {/* loss chart */}
        <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold">Loss curves</h3>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-primary" /> train
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-emerald-400" /> val
              </span>
            </div>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data?.metrics ?? []} margin={{ top: 5, right: 8, bottom: 0, left: -18 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="oklch(1 0 0 / 0.06)" />
                <XAxis
                  dataKey="step"
                  stroke="oklch(0.6 0 0)"
                  fontSize={10}
                  tickFormatter={(v) => `${(v / 1000).toFixed(1)}k`}
                />
                <YAxis stroke="oklch(0.6 0 0)" fontSize={10} domain={[0.8, "auto"]} />
                <Tooltip
                  contentStyle={{
                    background: "oklch(0.2 0.014 260)",
                    border: "1px solid oklch(1 0 0 / 0.1)",
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                  labelStyle={{ color: "oklch(0.7 0 0)" }}
                />
                <Line type="monotone" dataKey="trainLoss" stroke="oklch(0.72 0.16 190)" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valLoss" stroke="oklch(0.75 0.17 140)" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* LR schedule + perplexity */}
        <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold">LR schedule &amp; perplexity</h3>
            <div className="flex items-center gap-3 text-[11px]">
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-amber-400" /> lr
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-cyan-400" /> ppl
              </span>
            </div>
          </div>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data?.metrics ?? []} margin={{ top: 5, right: 8, bottom: 0, left: -18 }}>
                <defs>
                  <linearGradient id="lrGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="oklch(0.78 0.18 70)" stopOpacity={0.4} />
                    <stop offset="100%" stopColor="oklch(0.78 0.18 70)" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="oklch(1 0 0 / 0.06)" />
                <XAxis
                  dataKey="step"
                  stroke="oklch(0.6 0 0)"
                  fontSize={10}
                  tickFormatter={(v) => `${(v / 1000).toFixed(1)}k`}
                />
                <YAxis yAxisId="left" stroke="oklch(0.78 0.18 70)" fontSize={10} />
                <YAxis yAxisId="right" orientation="right" stroke="oklch(0.72 0.16 190)" fontSize={10} />
                <Tooltip
                  contentStyle={{
                    background: "oklch(0.2 0.014 260)",
                    border: "1px solid oklch(1 0 0 / 0.1)",
                    borderRadius: 8,
                    fontSize: 12,
                  }}
                />
                <Area
                  type="monotone"
                  yAxisId="left"
                  dataKey="lr"
                  stroke="oklch(0.78 0.18 70)"
                  strokeWidth={2}
                  fill="url(#lrGrad)"
                />
                <Line
                  type="monotone"
                  yAxisId="right"
                  dataKey="ppl"
                  stroke="oklch(0.72 0.16 190)"
                  strokeWidth={2}
                  dot={false}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* checkpoint log */}
      <div className="mt-4 rounded-xl border border-border/60 bg-card/40 backdrop-blur">
        <div className="flex items-center justify-between border-b border-border/60 px-4 py-2.5">
          <h3 className="text-sm font-semibold">Checkpoint log</h3>
          <span className="font-mono text-[10px] text-muted-foreground">checkpoints/small/</span>
        </div>
        <div className="max-h-64 overflow-y-auto scrollbar-thin">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-card/95 text-[10px] uppercase tracking-wide text-muted-foreground backdrop-blur">
              <tr className="border-b border-border/60">
                <th className="px-4 py-2 font-medium">step</th>
                <th className="px-3 py-2 font-medium">file</th>
                <th className="px-3 py-2 font-medium">val loss</th>
                <th className="px-3 py-2 font-medium">ppl</th>
                <th className="px-3 py-2 font-medium">size</th>
                <th className="px-3 py-2 font-medium">time</th>
              </tr>
            </thead>
            <tbody>
              {(data?.checkpoints ?? []).map((c) => (
                <tr key={c.step} className="border-b border-border/40 last:border-0 hover:bg-secondary/30">
                  <td className="px-4 py-2 font-mono text-primary">{c.step.toLocaleString()}</td>
                  <td className="px-3 py-2 font-mono">
                    {c.name}
                    {c.name.includes("best") && (
                      <span className="ml-1.5 rounded bg-emerald-500/15 px-1 py-0.5 text-[9px] text-emerald-300">
                        best
                      </span>
                    )}
                  </td>
                  <td className="px-3 py-2 font-mono text-emerald-300">{c.valLoss.toFixed(3)}</td>
                  <td className="px-3 py-2 font-mono text-cyan-300">{c.ppl.toFixed(2)}</td>
                  <td className="px-3 py-2 font-mono text-muted-foreground">{c.size}</td>
                  <td className="px-3 py-2 font-mono text-muted-foreground">{c.time}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </Section>
  );
}

function StatCard({
  icon: Icon,
  label,
  value,
  sub,
  accent,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  value: string;
  sub: string;
  accent: string;
}) {
  return (
    <div className="rounded-xl border border-border/60 bg-card/40 p-3 backdrop-blur">
      <div className="flex items-center gap-1.5 text-muted-foreground">
        <Icon className="h-3.5 w-3.5" />
        <span className="text-[10px] uppercase tracking-wide">{label}</span>
      </div>
      <p className={`mt-1 font-mono text-lg font-bold ${accent}`}>{value}</p>
      <p className="text-[10px] text-muted-foreground">{sub}</p>
    </div>
  );
}

function fmt(n: number) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(2)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return `${n}`;
}
