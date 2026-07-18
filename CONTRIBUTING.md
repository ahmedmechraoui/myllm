# Contributing to myLLM

First off — thank you for taking the time to contribute! 🎉

This project is maintained by **Ahmed Mechraoui**. All contributions (bug
reports, feature requests, docs, code) are welcome.

## Code of Conduct

By participating you agree to uphold the [Code of Conduct](./CODE_OF_CONDUCT.md).
Be kind, be patient, be technical.

## Ways to contribute

- 🐛 **Bug reports** — open an issue with a reproducible example.
- ✨ **Feature requests** — describe the use case before the implementation.
- 📖 **Documentation** — typos, clarifications, new guides.
- 🧪 **Code** — bug fixes, new modules, performance improvements, tests.
- 🎨 **The web UI** — the Next.js dashboard under `/src`.

## Getting started

1. **Fork** the repo and clone your fork.
2. **Install Python deps** (for the model code):

   ```bash
   cd myLLM
   pip install -r requirements.txt
   ```

3. **Install web deps** (for the dashboard):

   ```bash
   bun install
   bun run dev        # Next.js dashboard on :3000
   python mini-services/tokenizer-service/index.py   # tokenizer API on :3500
   ```

4. Create a feature branch: `git checkout -b feat/my-feature`.
5. Make your changes. Keep commits focused.
6. Run the linters:

   ```bash
   bun run lint               # web (ESLint)
   python -m py_compile $(find myLLM -name '*.py')   # python syntax check
   ```

7. Open a Pull Request against `main`.

## Code style

### Python (`myLLM/`)

- Python 3.10+.
- Type hints on all public functions/classes.
- Docstrings on every public module/class/function (Google style).
- Keep files under ~400 LOC; split when they grow.
- Lazy-import heavy/optional deps (torch, matplotlib, fastapi) so the package
  imports cleanly without them.
- Every script must be runnable: `python scripts/foo.py --help` should never
  crash with an ImportError.
- Comments explain *why*, not *what*.

### TypeScript / React (`src/`)

- Strict TypeScript.
- shadcn/ui components preferred over custom implementations.
- `"use client"` only where necessary; keep server components by default.
- No `any` without a justification comment.
- Tailwind classes for styling; no inline `style` unless dynamic.

## Commit messages

Use [Conventional Commits](https://www.conventionalcommits.org/):

```
feat: add RoPE scaling for long context
fix: correct KV-cache offset when prompt is pre-filled
docs: expand LoRA math in FINETUNING.md
refactor: split attention.py into rope/attention modules
chore: bump torch to 2.3
```

## Pull requests

- One logical change per PR.
- Include a clear description of **what** and **why**.
- Reference any issue: `Closes #123`.
- Screenshots/GIFs for UI changes.
- If you add a public API, update the docs.

## Reporting bugs

Open an issue and include:

- myLLM version (or git commit).
- Python / OS / GPU.
- Config file used (or the `--config` name).
- Full traceback.
- Minimal reproducible example.

## Feature requests

Open an issue with:

- The problem you're trying to solve.
- Your proposed solution (high level).
- Alternatives you considered.

## Repo layout

```
myLLM/        ← the Python LLM project (model, tokenizer, training, ...)
src/          ← the Next.js dashboard
mini-services/← standalone services (tokenizer HTTP API)
public/brand/ ← logo & brand assets
docs/         ← deep-dive markdown docs (under myLLM/docs)
```

## License

By contributing you agree your contributions will be licensed under the
[MIT License](./LICENSE).

— Ahmed Mechraoui
