"""Train a BPE tokenizer on a corpus and save vocab.json.

Usage:
    python scripts/train_tokenizer.py \\
        --data data/input.txt \\
        --vocab_size 1000 \\
        --out data/vocab.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``myllm`` importable when running this script directly.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from myllm.tokenizer import BPETokenizer
from myllm.dataset.utils import download_shakespeare


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a BPE tokenizer.")
    ap.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to a text file to train on. If omitted, downloads tiny shakespeare.",
    )
    ap.add_argument("--vocab_size", type=int, default=1000)
    ap.add_argument("--out", type=str, default="data/vocab.json")
    ap.add_argument(
        "--chunk_lines",
        type=int,
        default=1000,
        help="How many lines to feed per training iteration (memory control).",
    )
    args = ap.parse_args()

    if args.data is None:
        path = download_shakespeare("./data")
    else:
        path = Path(args.data)
    print(f"[train_tokenizer] reading {path}")
    text = path.read_text(encoding="utf-8")

    # Split into manageable chunks (BPE training holds all words in memory).
    lines = [ln for ln in text.split("\n") if ln.strip()]
    chunk_size = max(1, args.chunk_lines)
    corpus = [
        "\n".join(lines[i : i + chunk_size])
        for i in range(0, len(lines), chunk_size)
    ]

    tok = BPETokenizer.tiny()
    print(f"[train_tokenizer] training to vocab_size={args.vocab_size} ...")
    tok.train(corpus, vocab_size=args.vocab_size)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    print(f"[train_tokenizer] saved {out} (vocab_size={tok.vocab_size}, merges={len(tok.merges)})")

    # Quick sanity check.
    sample = "To be, or not to be."
    ids = tok.encode(sample)
    print(f"[train_tokenizer] sample: {sample!r} -> {len(ids)} tokens -> {tok.decode(ids)!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
