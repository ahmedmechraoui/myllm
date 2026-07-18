import { Github, Heart, Twitter } from "lucide-react";

export function SiteFooter() {
  return (
    <footer className="mt-auto border-t border-border/60 bg-card/40">
      <div className="mx-auto max-w-7xl px-4 py-8 sm:px-6">
        <div className="flex flex-col gap-4 md:flex-row md:items-center md:justify-between">
          <div className="flex items-center gap-2.5">
            <span className="h-8 w-8 overflow-hidden rounded-md ring-1 ring-primary/40">
              <img src="/brand/logo.png" alt="myLLM logo" className="h-full w-full object-cover" />
            </span>
            <div className="leading-tight">
              <p className="font-mono text-sm font-semibold">
                myLLM<span className="text-primary">.lab</span>
              </p>
              <p className="text-[11px] text-muted-foreground">
                An open-source, from-scratch small LLM ecosystem by{" "}
                <a
                  href="https://github.com/ahmedmechraoui"
                  target="_blank"
                  rel="noreferrer"
                  className="text-foreground/80 underline-offset-2 hover:text-primary hover:underline"
                >
                  Ahmed Mechraoui
                </a>
                . MIT licensed.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-muted-foreground">
            <span>
              <span className="text-foreground/80 font-medium">73</span> files
            </span>
            <span>
              <span className="text-foreground/80 font-medium">~6.2K</span> LOC Python
            </span>
            <span>
              <span className="text-foreground/80 font-medium">5</span> configs
            </span>
            <span>
              <span className="text-foreground/80 font-medium">6</span> roadmap phases
            </span>
            <span className="inline-flex items-center gap-1">
              built with <Heart className="h-3 w-3 fill-rose-500 text-rose-500" /> &amp; PyTorch
            </span>
          </div>
        </div>

        <div className="mt-6 flex flex-wrap gap-2 text-[11px] text-muted-foreground/80">
          {["model", "tokenizer", "dataset", "training", "inference", "finetune", "ecosystem", "plugins"].map((m) => (
            <span
              key={m}
              className="rounded border border-border/60 bg-secondary/30 px-1.5 py-0.5 font-mono"
            >
              myllm/{m}
            </span>
          ))}
        </div>

        <div className="mt-6 flex items-center justify-between border-t border-border/40 pt-4 text-[11px] text-muted-foreground">
          <span>
            © {new Date().getFullYear()} Ahmed Mechraoui. Released under the{" "}
            <a
              href="https://github.com/ahmedmechraoui/myLLM/blob/main/LICENSE"
              target="_blank"
              rel="noreferrer"
              className="text-foreground/80 underline-offset-2 hover:text-primary hover:underline"
            >
              MIT License
            </a>
            .
          </span>
          <div className="flex items-center gap-3">
            <a
              href="https://github.com/ahmedmechraoui/myLLM"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 hover:text-primary"
              aria-label="GitHub"
            >
              <Github className="h-3.5 w-3.5" /> GitHub
            </a>
            <a
              href="https://github.com/ahmedmechraoui"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 hover:text-primary"
              aria-label="Author"
            >
              <Twitter className="h-3.5 w-3.5" /> @ahmedmechraoui
            </a>
          </div>
        </div>
      </div>
    </footer>
  );
}
