"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, Brain, Eraser, Send, Sparkles, Square, Terminal, Wrench, Search } from "lucide-react";
import { Section, SectionHead } from "./section";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";

type Msg = { role: "user" | "assistant"; content: string };

const SUGGESTIONS = [
  "Explain how RoPE encodes position without a learned table.",
  "Walk me through a single forward pass of your transformer.",
  "What's the difference between RMSNorm and LayerNorm?",
  "How would I fine-tune you with LoRA on my own data?",
];

export function PlaygroundSection() {
  const [messages, setMessages] = useState<Msg[]>([
    {
      role: "assistant",
      content:
        "Hello — I'm **myLLM**, your from-scratch transformer. Ask me about my architecture, training, or how to fine-tune me. Sampling controls are on the right →",
    },
  ]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const abortRef = useRef<AbortController | null>(null);

  const [temperature, setTemperature] = useState(0.8);
  const [topP, setTopP] = useState(0.9);
  const [maxTokens, setMaxTokens] = useState(512);
  const [useMemory, setUseMemory] = useState(true);
  const [useRag, setUseRag] = useState(false);
  const [ragQuery, setRagQuery] = useState("attention and training");

  const scrollRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  const send = useCallback(
    async (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || streaming) return;
      setInput("");

      const history: Msg[] = [...messages, { role: "user", content: trimmed }];
      setMessages([...history, { role: "assistant", content: "" }]);
      setStreaming(true);

      const ac = new AbortController();
      abortRef.current = ac;

      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            messages: history.map((m) => ({ role: m.role, content: m.content })),
            temperature,
            top_p: topP,
            max_tokens: maxTokens,
            useMemory,
            useRag,
            ragQuery,
          }),
          signal: ac.signal,
        });

        if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";
        let acc = "";

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buffer += decoder.decode(value, { stream: true });
          const parts = buffer.split("\n\n");
          buffer = parts.pop() ?? "";
          for (const part of parts) {
            const line = part.trim();
            if (!line) continue;
            try {
              const obj = JSON.parse(line);
              if (obj.delta) {
                acc += obj.delta;
                setMessages((prev) => {
                  const next = [...prev];
                  next[next.length - 1] = { role: "assistant", content: acc };
                  return next;
                });
              } else if (obj.error) {
                setMessages((prev) => {
                  const next = [...prev];
                  next[next.length - 1] = {
                    role: "assistant",
                    content: `⚠️ ${obj.error}`,
                  };
                  return next;
                });
              }
            } catch {
              /* ignore parse noise */
            }
          }
        }
      } catch (err) {
        if ((err as Error).name !== "AbortError") {
          setMessages((prev) => {
            const next = [...prev];
            next[next.length - 1] = {
              role: "assistant",
              content: `⚠️ ${(err as Error).message || "request failed"}`,
            };
            return next;
          });
        }
      } finally {
        setStreaming(false);
        abortRef.current = null;
      }
    },
    [messages, streaming, temperature, topP, maxTokens, useMemory, useRag, ragQuery]
  );

  const stop = () => {
    abortRef.current?.abort();
    setStreaming(false);
  };

  const clear = () => {
    setMessages([
      {
        role: "assistant",
        content: "Context cleared. What would you like to explore?",
      },
    ]);
  };

  return (
    <Section id="playground" className="pt-10 sm:pt-14">
      <a
        href="/"
        className="mb-4 inline-flex items-center gap-1.5 text-xs text-muted-foreground transition-colors hover:text-primary"
      >
        <ArrowLeft className="h-3.5 w-3.5" />
        back to overview
      </a>
      <SectionHead
        eyebrow="live playground"
        title={
          <>
            Chat with <span className="text-gradient">myLLM</span>
          </>
        }
        desc="A real chatbot powered by the LLM skill, framed as your trained model. Toggle memory and RAG to see how the ecosystem augments the prompt. Sampling controls map 1:1 to myllm/inference/sampler.py."
      />

      <div className="grid gap-4 lg:grid-cols-[1.4fr_0.6fr]">
        {/* chat panel */}
        <div className="flex h-[560px] flex-col rounded-xl border border-border/60 bg-card/40 backdrop-blur">
          {/* header */}
          <div className="flex items-center justify-between border-b border-border/60 px-4 py-2.5">
            <div className="flex items-center gap-2">
              <span className="relative grid h-8 w-8 place-items-center rounded-md bg-gradient-to-br from-primary/30 to-accent/30 ring-1 ring-primary/40">
                <Terminal className="h-4 w-4 text-primary" />
                <span className="absolute -right-0.5 -top-0.5 h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
              </span>
              <div className="leading-tight">
                <p className="text-sm font-semibold">myLLM assistant</p>
                <p className="text-[10px] text-muted-foreground">
                  decoder-only · RoPE · SwiGLU · KV-cache
                </p>
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              {useMemory && (
                <Badge variant="outline" className="border-emerald-500/40 bg-emerald-500/10 text-emerald-300">
                  <Brain className="mr-1 h-3 w-3" /> memory
                </Badge>
              )}
              {useRag && (
                <Badge variant="outline" className="border-violet-500/40 bg-violet-500/10 text-violet-300">
                  <Search className="mr-1 h-3 w-3" /> rag
                </Badge>
              )}
              <Button
                size="sm"
                variant="ghost"
                onClick={clear}
                className="h-7 gap-1 text-[11px] text-muted-foreground"
              >
                <Eraser className="h-3 w-3" /> clear
              </Button>
            </div>
          </div>

          {/* messages */}
          <div ref={scrollRef} className="flex-1 space-y-3 overflow-y-auto p-4 scrollbar-thin">
            {messages.map((m, i) => (
              <MessageBubble key={i} msg={m} streaming={streaming && i === messages.length - 1} />
            ))}
          </div>

          {/* suggestions */}
          {messages.length <= 2 && (
            <div className="flex flex-wrap gap-1.5 px-4 pb-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  onClick={() => send(s)}
                  className="rounded-full border border-border/60 bg-secondary/30 px-2.5 py-1 text-[11px] text-muted-foreground transition-colors hover:border-primary/40 hover:text-foreground"
                >
                  {s}
                </button>
              ))}
            </div>
          )}

          {/* input */}
          <div className="border-t border-border/60 p-3">
            <div className="flex items-end gap-2">
              <Textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    send(input);
                  }
                }}
                placeholder="Ask myLLM anything…  (⏎ to send, ⇧⏎ for newline)"
                className="min-h-[44px] max-h-32 resize-none bg-background/60 text-sm"
                rows={1}
              />
              {streaming ? (
                <Button onClick={stop} size="icon" variant="destructive" className="h-11 w-11 shrink-0">
                  <Square className="h-4 w-4" />
                </Button>
              ) : (
                <Button
                  onClick={() => send(input)}
                  size="icon"
                  className="h-11 w-11 shrink-0"
                  disabled={!input.trim()}
                >
                  <Send className="h-4 w-4" />
                </Button>
              )}
            </div>
          </div>
        </div>

        {/* controls */}
        <div className="space-y-3">
          <ControlCard icon={Sparkles} title="Sampling">
            <div className="space-y-4">
              <div>
                <div className="mb-1 flex items-center justify-between">
                  <label className="text-xs text-muted-foreground">temperature</label>
                  <span className="font-mono text-xs text-primary">{temperature.toFixed(2)}</span>
                </div>
                <Slider
                  value={[temperature]}
                  onValueChange={(v) => setTemperature(v[0])}
                  min={0}
                  max={2}
                  step={0.05}
                />
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between">
                  <label className="text-xs text-muted-foreground">top_p</label>
                  <span className="font-mono text-xs text-primary">{topP.toFixed(2)}</span>
                </div>
                <Slider value={[topP]} onValueChange={(v) => setTopP(v[0])} min={0.1} max={1} step={0.05} />
              </div>
              <div>
                <div className="mb-1 flex items-center justify-between">
                  <label className="text-xs text-muted-foreground">max_tokens</label>
                  <span className="font-mono text-xs text-primary">{maxTokens}</span>
                </div>
                <Slider
                  value={[maxTokens]}
                  onValueChange={(v) => setMaxTokens(v[0])}
                  min={64}
                  max={2048}
                  step={64}
                />
              </div>
            </div>
          </ControlCard>

          <ControlCard icon={Brain} title="Ecosystem">
            <div className="space-y-3">
              <Toggle
                label="Short-term memory"
                desc="inject recent context"
                checked={useMemory}
                onCheckedChange={setUseMemory}
              />
              <Toggle
                label="RAG retrieval"
                desc="search local knowledge base"
                checked={useRag}
                onCheckedChange={setUseRag}
              />
              {useRag && (
                <div>
                  <label className="mb-1 block text-[10px] uppercase tracking-wide text-muted-foreground">
                    rag query
                  </label>
                  <input
                    value={ragQuery}
                    onChange={(e) => setRagQuery(e.target.value)}
                    className="w-full rounded-md border border-border bg-background/60 px-2 py-1.5 font-mono text-xs text-foreground focus:border-primary/50 focus:outline-none"
                  />
                </div>
              )}
            </div>
          </ControlCard>

          <ControlCard icon={Wrench} title="Tools available">
            <div className="flex flex-wrap gap-1.5">
              {["calculator", "datetime", "web_fetch", "echo"].map((t) => (
                <span
                  key={t}
                  className="rounded border border-border/60 bg-secondary/30 px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground"
                >
                  {t}
                </span>
              ))}
            </div>
            <p className="mt-2 text-[10px] text-muted-foreground">
              Tools are auto-invoked when the model emits{" "}
              <code className="font-mono text-amber-300">{"<tool>…</tool>"}</code> calls.
            </p>
          </ControlCard>
        </div>
      </div>
    </Section>
  );
}

function MessageBubble({ msg, streaming }: { msg: Msg; streaming?: boolean }) {
  const isUser = msg.role === "user";
  return (
    <div className={`flex gap-2.5 ${isUser ? "flex-row-reverse" : ""}`}>
      <span
        className={`grid h-8 w-8 shrink-0 place-items-center rounded-md ring-1 ${
          isUser
            ? "bg-secondary/60 ring-border"
            : "bg-gradient-to-br from-primary/30 to-accent/30 ring-primary/40"
        }`}
      >
        {isUser ? (
          <span className="text-[11px] font-bold">you</span>
        ) : (
          <Terminal className="h-4 w-4 text-primary" />
        )}
      </span>
      <div
        className={`max-w-[80%] rounded-lg px-3 py-2 text-sm leading-relaxed ${
          isUser
            ? "bg-primary/15 text-foreground"
            : "border border-border/60 bg-background/50 text-foreground/90"
        }`}
      >
        {msg.content ? (
          <FormattedText text={msg.content} streaming={streaming} />
        ) : (
          <span className="inline-flex items-center gap-1 text-muted-foreground">
            <span className="flex gap-0.5">
              <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-primary [animation-delay:-0.3s]" />
              <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-primary [animation-delay:-0.15s]" />
              <span className="h-1.5 w-1.5 animate-bounce rounded-full bg-primary" />
            </span>
          </span>
        )}
      </div>
    </div>
  );
}

/** Tiny markdown-ish renderer (bold, inline code, code blocks). */
function FormattedText({ text, streaming }: { text: string; streaming?: boolean }) {
  const parts = text.split(/(```[\s\S]*?```)/g);
  return (
    <div className="space-y-2">
      {parts.map((p, i) => {
        if (p.startsWith("```")) {
          const body = p.replace(/^```[a-zA-Z]*\n?/, "").replace(/```$/, "");
          return (
            <pre key={i} className="overflow-x-auto rounded-md border border-border/60 bg-background/80 p-2.5 font-mono text-[11px] leading-relaxed text-foreground/90 scrollbar-thin">
              {body}
            </pre>
          );
        }
        // inline formatting
        const html = p
          .replace(/&/g, "&amp;")
          .replace(/</g, "&lt;")
          .replace(/\*\*([^*]+)\*\*/g, '<strong class="text-foreground font-semibold">$1</strong>')
          .replace(
            /`([^`]+)`/g,
            '<code class="rounded bg-secondary/60 px-1 py-0.5 font-mono text-[12px] text-primary">$1</code>'
          );
        return (
          <p key={i} className="whitespace-pre-wrap break-words" dangerouslySetInnerHTML={{ __html: html }} />
        );
      })}
      {streaming && <span className="animate-blink text-primary">▍</span>}
    </div>
  );
}

function ControlCard({
  icon: Icon,
  title,
  children,
}: {
  icon: React.ComponentType<{ className?: string }>;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-xl border border-border/60 bg-card/40 p-4 backdrop-blur">
      <div className="mb-3 flex items-center gap-2">
        <Icon className="h-4 w-4 text-primary" />
        <h3 className="text-sm font-semibold">{title}</h3>
      </div>
      {children}
    </div>
  );
}

function Toggle({
  label,
  desc,
  checked,
  onCheckedChange,
}: {
  label: string;
  desc: string;
  checked: boolean;
  onCheckedChange: (v: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <div className="leading-tight">
        <p className="text-xs font-medium">{label}</p>
        <p className="text-[10px] text-muted-foreground">{desc}</p>
      </div>
      <Switch checked={checked} onCheckedChange={onCheckedChange} />
    </div>
  );
}
