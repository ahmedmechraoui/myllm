"use client";

import { useCallback, useEffect, useState } from "react";
import {
  ArrowLeftRight,
  Boxes,
  Hash,
  Loader2,
  Play,
  RotateCcw,
  Sparkles,
  Type,
  Zap,
} from "lucide-react";
import { Section, SectionHead } from "./section";
import { Textarea } from "@/components/ui/textarea";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Badge } from "@/components/ui/badge";

type Token = { id: number; piece: string };
type EncodeResp = {
  ids: number[];
  n_ids: number;
  n_bytes: number;
  tokens: Token[];
};
type VocabResp = {
  size: number;
  n_merges: number;
  specials: Record<string, string>;
  sample: { token: string; id: number }[];
};
type TrainResp = {
  vocab_size: number;
  n_merges: number;
  sample_merges: [string, string][];
};

const DEFAULT_TEXT = "Hello, world! This is myLLM, a small transformer I trained myself.";

const SAMPLE_TEXTS = [
  {
    label: "English prose",
    text: "The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs.",
  },
  {
    label: "Code snippet",
    text: "def forward(self, x):\n    return self.model(x) + self.residual",
  },
  {
    label: "Shakespeare",
    text: "To be, or not to be, that is the question:\nWhether 'tis nobler in the mind to suffer.",
  },
  {
    label: "Mixed punctuation",
    text: "GPT-4 (2023) costs ~$20/1M tokens — that's 0.02¢/1K!",
  },
];

// color palette for token chips, cycles
const TOKEN_COLORS = [
  "border-cyan-500/40 bg-cyan-500/10 text-cyan-100",
  "border-violet-500/40 bg-violet-500/10 text-violet-100",
  "border-emerald-500/40 bg-emerald-500/10 text-emerald-100",
  "border-amber-500/40 bg-amber-500/10 text-amber-100",
  "border-rose-500/40 bg-rose-500/10 text-rose-100",
  "border-sky-500/40 bg-sky-500/10 text-sky-100",
  "border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-100",
  "border-teal-500/40 bg-teal-500/10 text-teal-100",
];

function colorFor(id: number) {
  return TOKEN_COLORS[id % TOKEN_COLORS.length];
}

// render the special space char (Ġ) and newlines visibly
function renderPiece(piece: string) {
  return piece
    .replace(/\u0120/g, "␣")
    .replace(/\n/g, "↵")
    .replace(/\t/g, "→")
    .replace(/\r/g, "⏎");
}

export function TokenizerSection() {
  const [text, setText] = useState(DEFAULT_TEXT);
  const [result, setResult] = useState<EncodeResp | null>(null);
  const [vocab, setVocab] = useState<VocabResp | null>(null);
  const [loading, setLoading] = useState(false);
  const [trainOpen, setTrainOpen] = useState(false);
  const [trainText, setTrainText] = useState("");
  const [trainVocab, setTrainVocab] = useState(300);
  const [training, setTraining] = useState(false);
  const [trainResult, setTrainResult] = useState<TrainResp | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadVocab = useCallback(async () => {
    try {
      const r = await fetch("/api/tokenizer?action=vocab");
      const d = await r.json();
      if (!d.error) setVocab(d);
    } catch {
      /* ignore */
    }
  }, []);

  useEffect(() => {
    loadVocab();
  }, [loadVocab]);

  const encode = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const r = await fetch("/api/tokenizer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "encode", text }),
      });
      const d = await r.json();
      if (d.error) setError(d.error);
      else setResult(d);
    } catch (e) {
      setError(e instanceof Error ? e.message : "encode failed");
    } finally {
      setLoading(false);
    }
  }, [text]);

  // encode once on mount with default text
  useEffect(() => {
    encode();
  }, [encode]);

  const train = useCallback(async () => {
    setTraining(true);
    setError(null);
    setTrainResult(null);
    try {
      const r = await fetch("/api/tokenizer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "train", text: trainText, vocab_size: trainVocab }),
      });
      const d = await r.json();
      if (d.error) setError(d.error);
      else {
        setTrainResult(d);
        // refresh vocab + re-encode current text with the new tokenizer
        await loadVocab();
        await encode();
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "train failed");
    } finally {
      setTraining(false);
    }
  }, [trainText, trainVocab, loadVocab, encode]);

  const reset = useCallback(async () => {
    setError(null);
    setTrainResult(null);
    setTrainText("");
    // re-train the service vocab to tiny by restarting is not possible from
    // here; instead just re-encode with whatever is loaded.
    await loadVocab();
    await encode();
  }, [loadVocab, encode]);

  const compressionRatio = result ? (result.n_bytes / Math.max(1, result.n_ids)).toFixed(2) : "—";
  const avgPieceLen = result ? (result.n_bytes / Math.max(1, result.n_ids)).toFixed(1) : "—";

  return (
    <Section id="tokenizer">
      <SectionHead
        eyebrow="live tokenizer playground"
        title={
          <>
            Watch text become <span className="text-gradient">tokens</span>
          </>
        }
        desc="This runs the REAL byte-level BPE tokenizer from myllm/tokenizer/bpe.py — no mock, no stub. Encode text into token ids, train a fresh vocab on your own corpus, and watch the compression ratio change. Backed by a Python mini-service on port 3500."
      />

      {error && (
        <div className="mb-4 rounded-lg border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive">
          <span className="font-mono">⚠</span> {error}
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-[1.2fr_0.8fr]">
        {/* left: encoder */}
        <div className="space-y-4">
          {/* input */}
          <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
            <div className="mb-2 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold">
                <Type className="h-4 w-4 text-primary" />
                Input text
              </h3>
              <span className="font-mono text-[10px] text-muted-foreground">
                {text.length} chars · {new Blob([text]).size} bytes
              </span>
            </div>
            <Textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              className="min-h-[80px] resize-none bg-background/60 font-mono text-sm"
              placeholder="Type something to tokenize…"
            />
            <div className="mt-2 flex flex-wrap gap-1.5">
              {SAMPLE_TEXTS.map((s) => (
                <button
                  key={s.label}
                  onClick={() => setText(s.text)}
                  className="rounded-full border border-border/60 bg-secondary/30 px-2 py-0.5 text-[10px] text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
                >
                  {s.label}
                </button>
              ))}
            </div>
          </div>

          {/* token chips */}
          <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold">
                <Boxes className="h-4 w-4 text-primary" />
                Tokens
                {result && (
                  <Badge variant="outline" className="ml-1 border-primary/40 bg-primary/10 text-primary">
                    {result.n_ids} tokens
                  </Badge>
                )}
              </h3>
              <Button onClick={encode} size="sm" disabled={loading} className="h-7 gap-1 text-[11px]">
                {loading ? <Loader2 className="h-3 w-3 animate-spin" /> : <Play className="h-3 w-3" />}
                encode
              </Button>
            </div>

            {result ? (
              <>
                <div className="flex flex-wrap gap-1.5">
                  {result.tokens.map((tok, i) => (
                    <span
                      key={i}
                      className={`group relative inline-flex items-center rounded-md border px-1.5 py-0.5 font-mono text-[11px] ${colorFor(
                        tok.id
                      )}`}
                      title={`id: ${tok.id}`}
                    >
                      <span className="mr-1 text-[9px] opacity-50">{i}</span>
                      <span className="whitespace-pre">{renderPiece(tok.piece) || "∅"}</span>
                      <span className="ml-1 text-[9px] opacity-60">#{tok.id}</span>
                    </span>
                  ))}
                </div>

                {/* id sequence */}
                <div className="mt-3 rounded-lg border border-border/60 bg-background/40 p-2.5">
                  <p className="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">id sequence</p>
                  <code className="block overflow-x-auto font-mono text-[11px] text-emerald-300 scrollbar-thin">
                    [{result.ids.join(", ")}]
                  </code>
                </div>
              </>
            ) : (
              <div className="flex h-24 items-center justify-center text-sm text-muted-foreground">
                {loading ? (
                  <span className="flex items-center gap-2">
                    <Loader2 className="h-4 w-4 animate-spin" /> encoding…
                  </span>
                ) : (
                  "Click encode to tokenize."
                )}
              </div>
            )}
          </div>
        </div>

        {/* right: stats + vocab + train */}
        <div className="space-y-3">
          {/* stats */}
          <div className="grid grid-cols-3 gap-2">
            <Stat icon={Hash} label="tokens" value={result ? String(result.n_ids) : "—"} accent="text-primary" />
            <Stat icon={Zap} label="chars/tok" value={compressionRatio} accent="text-emerald-300" />
            <Stat icon={ArrowLeftRight} label="bytes" value={result ? String(result.n_bytes) : "—"} accent="text-cyan-300" />
          </div>

          {/* vocab info */}
          <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
            <div className="mb-2 flex items-center justify-between">
              <h3 className="flex items-center gap-2 text-sm font-semibold">
                <Boxes className="h-4 w-4 text-primary" />
                Active vocabulary
              </h3>
              {vocab && (
                <Badge variant="outline" className="border-violet-500/40 bg-violet-500/10 text-violet-300">
                  {vocab.size} tokens · {vocab.n_merges} merges
                </Badge>
              )}
            </div>
            {vocab ? (
              <>
                <div className="mb-3 grid grid-cols-2 gap-1.5">
                  {Object.entries(vocab.specials).map(([name, text]) => (
                    <div key={name} className="flex items-center justify-between rounded border border-border/50 bg-background/40 px-1.5 py-0.5">
                      <span className="font-mono text-[10px] text-muted-foreground">{name}</span>
                      <code className="font-mono text-[10px] text-amber-300">{text}</code>
                    </div>
                  ))}
                </div>
                <p className="mb-1 text-[10px] uppercase tracking-wide text-muted-foreground">vocab sample</p>
                <div className="flex flex-wrap gap-1">
                  {vocab.sample.slice(0, 16).map((s, i) => (
                    <span
                      key={i}
                      className="rounded border border-border/50 bg-secondary/30 px-1 py-0.5 font-mono text-[9px] text-foreground/70"
                      title={`id: ${s.id}`}
                    >
                      {renderPiece(s.token) || "∅"}
                    </span>
                  ))}
                </div>
              </>
            ) : (
              <div className="flex h-16 items-center justify-center text-xs text-muted-foreground">
                <Loader2 className="mr-2 h-3 w-3 animate-spin" /> loading vocab…
              </div>
            )}
          </div>

          {/* train panel */}
          <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
            <button
              onClick={() => setTrainOpen((o) => !o)}
              className="flex w-full items-center justify-between text-left"
            >
              <span className="flex items-center gap-2 text-sm font-semibold">
                <Sparkles className="h-4 w-4 text-primary" />
                Train your own BPE
              </span>
              <span className="text-[10px] text-muted-foreground">{trainOpen ? "▲ hide" : "▼ show"}</span>
            </button>

            {trainOpen && (
              <div className="mt-3 space-y-3">
                <p className="text-[11px] text-muted-foreground">
                  Paste a corpus and a target vocab size. The service trains a fresh byte-level BPE on it,
                  saves to <code className="font-mono text-amber-300">data/vocab.json</code>, then re-encodes
                  your input text above with the new vocab.
                </p>
                <Textarea
                  value={trainText}
                  onChange={(e) => setTrainText(e.target.value)}
                  className="min-h-[70px] resize-none bg-background/60 font-mono text-xs"
                  placeholder={"Paste training corpus here…\nEach line becomes a document."}
                />
                <div>
                  <div className="mb-1 flex items-center justify-between">
                    <label className="text-xs text-muted-foreground">target vocab size</label>
                    <span className="font-mono text-xs text-primary">{trainVocab}</span>
                  </div>
                  <Slider
                    value={[trainVocab]}
                    onValueChange={(v) => setTrainVocab(v[0])}
                    min={100}
                    max={2000}
                    step={50}
                  />
                </div>
                <div className="flex gap-2">
                  <Button onClick={train} size="sm" disabled={training || trainText.length < 20} className="flex-1 gap-1">
                    {training ? <Loader2 className="h-3 w-3 animate-spin" /> : <Play className="h-3 w-3" />}
                    {training ? "training…" : "train BPE"}
                  </Button>
                  <Button onClick={reset} size="sm" variant="outline" className="gap-1">
                    <RotateCcw className="h-3 w-3" />
                  </Button>
                </div>
                {trainText.length > 0 && trainText.length < 20 && (
                  <p className="text-[10px] text-amber-300">need at least 20 characters</p>
                )}
                {trainResult && (
                  <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 p-2.5 text-[11px]">
                    <p className="font-semibold text-emerald-200">
                      ✓ trained: {trainResult.vocab_size} tokens, {trainResult.n_merges} merges
                    </p>
                    {trainResult.sample_merges.length > 0 && (
                      <div className="mt-1.5">
                        <p className="text-[9px] uppercase text-muted-foreground">first merges</p>
                        <div className="mt-0.5 flex flex-wrap gap-1">
                          {trainResult.sample_merges.map((m, i) => (
                            <span key={i} className="rounded bg-background/50 px-1 py-0.5 font-mono text-[9px] text-foreground/80">
                              {renderPiece(m[0])}+{renderPiece(m[1])}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </Section>
  );
}

function Stat({
  icon: Icon,
  label,
  value,
  accent,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  value: string;
  accent: string;
}) {
  return (
    <div className="rounded-lg border border-border/60 bg-card/40 p-3 backdrop-blur">
      <div className="flex items-center gap-1 text-muted-foreground">
        <Icon className="h-3.5 w-3.5" />
        <span className="text-[10px] uppercase tracking-wide">{label}</span>
      </div>
      <p className={`mt-1 font-mono text-base font-bold ${accent}`}>{value}</p>
    </div>
  );
}
