"use client";

import { useEffect, useState } from "react";
import { Github, MessageSquare, Terminal } from "lucide-react";

const SECTIONS = [
  { id: "overview", label: "Overview" },
  { id: "architecture", label: "Architecture" },
  { id: "configs", label: "Configs" },
  { id: "tokenizer", label: "Tokenizer" },
  { id: "training", label: "Training" },
  { id: "code", label: "Code" },
  { id: "ecosystem", label: "Ecosystem" },
  { id: "roadmap", label: "Roadmap" },
];

export function SiteHeader() {
  const [active, setActive] = useState("overview");
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => {
      setScrolled(window.scrollY > 8);
      // detect active section
      const offsets = SECTIONS.map((s) => {
        const el = document.getElementById(s.id);
        if (!el) return { id: s.id, top: Infinity };
        return { id: s.id, top: Math.abs(el.getBoundingClientRect().top - 120) };
      });
      offsets.sort((a, b) => a.top - b.top);
      if (offsets[0]) setActive(offsets[0].id);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  const go = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      const y = el.getBoundingClientRect().top + window.scrollY - 76;
      window.scrollTo({ top: y, behavior: "smooth" });
    }
  };

  return (
    <header
      className={`sticky top-0 z-50 w-full transition-all ${
        scrolled ? "glass border-b border-border/60" : "bg-transparent"
      }`}
    >
      <div className="mx-auto flex h-16 max-w-7xl items-center gap-3 px-4 sm:px-6">
        <button
          onClick={() => go("overview")}
          className="group flex items-center gap-2.5"
          aria-label="myLLM home"
        >
          <span className="relative h-9 w-9 overflow-hidden rounded-lg ring-1 ring-primary/40">
            <img
              src="/brand/logo.png"
              alt="myLLM logo"
              className="h-full w-full object-cover"
            />
          </span>
          <span className="flex flex-col leading-none">
            <span className="font-mono text-sm font-bold tracking-tight">
              myLLM<span className="text-primary">.lab</span>
            </span>
            <span className="text-[10px] text-muted-foreground">by Ahmed Mechraoui</span>
          </span>
        </button>

        <nav className="ml-2 hidden items-center gap-0.5 lg:flex" aria-label="Sections">
          {SECTIONS.map((s) => (
            <button
              key={s.id}
              onClick={() => go(s.id)}
              className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                active === s.id
                  ? "bg-primary/15 text-primary"
                  : "text-muted-foreground hover:text-foreground hover:bg-secondary/60"
              }`}
            >
              {s.label}
            </button>
          ))}
        </nav>

        <div className="ml-auto flex items-center gap-2">
          <span className="hidden items-center gap-1.5 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 text-[10px] font-medium text-emerald-300 sm:flex">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
            runtime ready
          </span>
          <a
            href="/chat"
            className="inline-flex h-8 items-center gap-1.5 rounded-md bg-primary px-2.5 text-xs font-semibold text-primary-foreground transition-all hover:glow-cyan"
          >
            <MessageSquare className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Chat</span>
          </a>
          <a
            href="#code"
            onClick={(e) => {
              e.preventDefault();
              go("code");
            }}
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-secondary/40 px-2.5 text-xs font-medium text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
          >
            <Terminal className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">Code</span>
          </a>
          <a
            href="https://github.com/ahmedmechraoui/myLLM"
            target="_blank"
            rel="noreferrer"
            className="inline-flex h-8 items-center gap-1.5 rounded-md border border-border bg-secondary/40 px-2.5 text-xs font-medium text-muted-foreground hover:text-foreground hover:bg-secondary transition-colors"
          >
            <Github className="h-3.5 w-3.5" />
            <span className="hidden sm:inline">GitHub</span>
          </a>
        </div>
      </div>

      {/* mobile section scroller */}
      <div className="flex max-w-full gap-1 overflow-x-auto px-4 pb-2 md:hidden scrollbar-thin lg:hidden">
        {SECTIONS.map((s) => (
          <button
            key={s.id}
            onClick={() => go(s.id)}
            className={`shrink-0 rounded-md px-2.5 py-1 text-[11px] font-medium transition-colors ${
              active === s.id ? "bg-primary/15 text-primary" : "text-muted-foreground"
            }`}
          >
            {s.label}
          </button>
        ))}
      </div>
    </header>
  );
}
