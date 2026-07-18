"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { ChevronRight, FileCode2, FileText, Folder, FolderOpen, Loader2, Copy, Check } from "lucide-react";
import { Section, SectionHead } from "./section";
import { Button } from "@/components/ui/button";

type TreeNode = {
  name: string;
  path: string;
  type: "dir" | "file";
  size?: number;
  ext?: string;
  children?: TreeNode[];
};

type FileResp = {
  path: string;
  ext: string;
  size: number;
  truncated?: boolean;
  content: string;
};

const EXT_LABEL: Record<string, string> = {
  ".py": "python",
  ".yaml": "yaml",
  ".yml": "yaml",
  ".md": "markdown",
  ".json": "json",
  ".txt": "text",
  ".toml": "toml",
};

export function CodeSection() {
  const [tree, setTree] = useState<TreeNode[] | null>(null);
  const [open, setOpen] = useState<Record<string, boolean>>({
    "myllm": true,
    "myllm/model": true,
    "configs": true,
  });
  const [current, setCurrent] = useState<string | null>(null);
  const [file, setFile] = useState<FileResp | null>(null);
  const [loading, setLoading] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    fetch("/api/code?tree=1")
      .then((r) => r.json())
      .then((d) => {
        setTree(d.tree);
        // auto-open a nice default file
        setCurrent("myllm/model/transformer.py");
      })
      .catch(() => setTree([]));
  }, []);

  useEffect(() => {
    if (!current) return;
    let cancelled = false;
    const load = async () => {
      setLoading(true);
      setFile(null);
      try {
        const r = await fetch(`/api/code?file=${encodeURIComponent(current)}`);
        const d = await r.json();
        if (!cancelled) setFile(d);
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    load();
    return () => {
      cancelled = true;
    };
  }, [current]);

  const toggle = (path: string) => setOpen((o) => ({ ...o, [path]: !o[path] }));

  const copyAll = useCallback(() => {
    if (!file) return;
    navigator.clipboard.writeText(file.content).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    });
  }, [file]);

  const lineCount = useMemo(() => (file ? file.content.split("\n").length : 0), [file]);

  return (
    <Section id="code">
      <SectionHead
        eyebrow="code browser"
        title={
          <>
            Read the <span className="text-gradient">real source</span>
          </>
        }
        desc="This isn't pseudo-code — it's the actual myLLM/ project, read live from disk. Browse the tree, open any file, and read the documented implementation. Every file is runnable."
      />

      <div className="grid gap-4 lg:grid-cols-[280px_1fr]">
        {/* tree */}
        <div className="max-h-[600px] overflow-y-auto rounded-xl border border-border/60 bg-card/40 p-2 backdrop-blur scrollbar-thin">
          <div className="flex items-center gap-2 px-2 py-1.5 text-[10px] uppercase tracking-wide text-muted-foreground">
            <FolderOpen className="h-3.5 w-3.5" /> myLLM/
          </div>
          {tree ? (
            <Tree
              nodes={tree}
              depth={0}
              open={open}
              toggle={toggle}
              current={current}
              onSelect={setCurrent}
            />
          ) : (
            <div className="flex items-center gap-2 px-3 py-4 text-xs text-muted-foreground">
              <Loader2 className="h-3.5 w-3.5 animate-spin" /> loading tree…
            </div>
          )}
        </div>

        {/* viewer */}
        <div className="flex h-[600px] flex-col overflow-hidden rounded-xl border border-border/60 bg-card/40 backdrop-blur">
          <div className="flex items-center justify-between border-b border-border/60 px-3 py-2">
            <div className="flex min-w-0 items-center gap-2">
              <FileCode2 className="h-4 w-4 shrink-0 text-primary" />
              <code className="truncate font-mono text-xs text-foreground/90">
                myLLM/{current ?? "—"}
              </code>
              {file && (
                <span className="ml-1 shrink-0 rounded border border-border/60 px-1.5 py-0.5 font-mono text-[9px] text-muted-foreground">
                  {EXT_LABEL[file.ext] ?? file.ext}
                </span>
              )}
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {file && (
                <>
                  <span className="font-mono text-[10px] text-muted-foreground">
                    {lineCount} lines · {(file.size / 1024).toFixed(1)}KB
                  </span>
                  <Button size="sm" variant="ghost" onClick={copyAll} className="h-7 gap-1 text-[11px]">
                    {copied ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                    {copied ? "copied" : "copy"}
                  </Button>
                </>
              )}
            </div>
          </div>

          <div className="flex-1 overflow-auto bg-background/40 scrollbar-thin">
            {loading ? (
              <div className="flex h-full items-center justify-center text-muted-foreground">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" /> loading file…
              </div>
            ) : file ? (
              <CodeBlock content={file.content} ext={file.ext} />
            ) : (
              <div className="flex h-full items-center justify-center text-sm text-muted-foreground">
                Select a file from the tree.
              </div>
            )}
          </div>
        </div>
      </div>
    </Section>
  );
}

function Tree({
  nodes,
  depth,
  open,
  toggle,
  current,
  onSelect,
}: {
  nodes: TreeNode[];
  depth: number;
  open: Record<string, boolean>;
  toggle: (p: string) => void;
  current: string | null;
  onSelect: (p: string) => void;
}) {
  return (
    <ul className={depth === 0 ? "" : "ml-2 border-l border-border/40"}>
      {nodes.map((n) => {
        const isOpen = open[n.path];
        const isCurrent = current === n.path;
        return (
          <li key={n.path}>
            {n.type === "dir" ? (
              <>
                <button
                  onClick={() => toggle(n.path)}
                  className="flex w-full items-center gap-1 rounded px-2 py-1 text-left text-xs hover:bg-secondary/50"
                  style={{ paddingLeft: depth * 10 + 8 }}
                >
                  <ChevronRight
                    className={`h-3 w-3 shrink-0 text-muted-foreground transition-transform ${isOpen ? "rotate-90" : ""}`}
                  />
                  {isOpen ? (
                    <FolderOpen className="h-3.5 w-3.5 shrink-0 text-amber-400/80" />
                  ) : (
                    <Folder className="h-3.5 w-3.5 shrink-0 text-amber-400/60" />
                  )}
                  <span className="font-mono truncate">{n.name}</span>
                </button>
                {isOpen && n.children && (
                  <Tree
                    nodes={n.children}
                    depth={depth + 1}
                    open={open}
                    toggle={toggle}
                    current={current}
                    onSelect={onSelect}
                  />
                )}
              </>
            ) : (
              <button
                onClick={() => onSelect(n.path)}
                className={`flex w-full items-center gap-1 rounded px-2 py-1 text-left text-xs transition-colors ${
                  isCurrent
                    ? "bg-primary/15 text-primary"
                    : "text-muted-foreground hover:bg-secondary/50 hover:text-foreground"
                }`}
                style={{ paddingLeft: depth * 10 + 8 }}
              >
                <FileText className="h-3 w-3 shrink-0 opacity-60" />
                <span className="font-mono truncate">{n.name}</span>
              </button>
            )}
          </li>
        );
      })}
    </ul>
  );
}

/** Lightweight syntax highlighter for python / yaml / md. */
function CodeBlock({ content, ext }: { content: string; ext: string }) {
  const lines = content.split("\n");
  return (
    <div className="flex font-mono text-[12px] leading-relaxed">
      {/* line numbers */}
      <div className="select-none border-r border-border/40 px-2 py-3 text-right text-muted-foreground/40">
        {lines.map((_, i) => (
          <div key={i}>{i + 1}</div>
        ))}
      </div>
      <pre className="flex-1 overflow-x-auto py-3 pl-3 pr-4 scrollbar-thin">
        <code>{highlight(content, ext)}</code>
      </pre>
    </div>
  );
}

function highlight(code: string, ext: string): React.ReactNode {
  const lines = code.split("\n");
  return lines.map((line, i) => (
    <div key={i} className="whitespace-pre">
      {highlightLine(line, ext)}
    </div>
  ));
}

function highlightLine(line: string, ext: string): React.ReactNode {
  // comments
  if (ext === ".py") {
    const commentIdx = findComment(line, "#");
    if (commentIdx === 0) return <span className="text-muted-foreground/70 italic">{line}</span>;
    if (commentIdx > 0) {
      return (
        <>
          {highlightPyTokens(line.slice(0, commentIdx))}
          <span className="text-muted-foreground/70 italic">{line.slice(commentIdx)}</span>
        </>
      );
    }
    return highlightPyTokens(line);
  }
  if (ext === ".yaml" || ext === ".yml") {
    const m = line.match(/^(\s*)([\w.-]+)(:)(.*)$/);
    if (m) {
      return (
        <>
          {m[1]}
          <span className="text-violet-300">{m[2]}</span>
          <span className="text-muted-foreground">{m[3]}</span>
          <span className="text-emerald-300">{m[4]}</span>
        </>
      );
    }
    if (line.trim().startsWith("#")) return <span className="text-muted-foreground/70 italic">{line}</span>;
    return <span className="text-foreground/80">{line}</span>;
  }
  if (ext === ".md") {
    if (line.startsWith("#")) return <span className="text-primary font-semibold">{line}</span>;
    if (line.startsWith("-") || line.startsWith("*")) return <span className="text-foreground/80">{line}</span>;
    return <span className="text-foreground/70">{line}</span>;
  }
  return <span className="text-foreground/80">{line}</span>;
}

function findComment(line: string, marker: string): number {
  let inStr: string | null = null;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (inStr) {
      if (c === inStr && line[i - 1] !== "\\") inStr = null;
    } else if (c === '"' || c === "'") {
      inStr = c;
    } else if (c === marker) {
      return i;
    }
  }
  return -1;
}

const PY_KW = new Set([
  "def","class","return","if","elif","else","for","while","import","from","as","in","is","not","and","or",
  "try","except","finally","raise","with","yield","lambda","pass","break","continue","global","nonlocal",
  "assert","del","async","await","True","False","None","self","cls",
]);

function highlightPyTokens(text: string): React.ReactNode {
  // tokenize by word boundaries / strings / numbers
  const parts: React.ReactNode[] = [];
  const regex = /(\"[^\"]*\"|'[^']*')|(\b\d+\.?\d*\b)|(\b[A-Za-z_]\w*\b)|(\s+)|([^\w\s])/g;
  let m: RegExpExecArray | null;
  let key = 0;
  while ((m = regex.exec(text)) !== null) {
    if (m[1]) {
      parts.push(<span key={key++} className="text-emerald-300">{m[1]}</span>);
    } else if (m[2]) {
      parts.push(<span key={key++} className="text-amber-300">{m[2]}</span>);
    } else if (m[3]) {
      const w = m[3];
      if (PY_KW.has(w)) {
        parts.push(<span key={key++} className="text-violet-300 font-medium">{w}</span>);
      } else if (/^[A-Z]/.test(w)) {
        parts.push(<span key={key++} className="text-cyan-300">{w}</span>);
      } else {
        parts.push(<span key={key++} className="text-foreground/90">{w}</span>);
      }
    } else if (m[4]) {
      parts.push(<span key={key++}>{m[4]}</span>);
    } else if (m[5]) {
      parts.push(<span key={key++} className="text-muted-foreground">{m[5]}</span>);
    }
  }
  return parts;
}
