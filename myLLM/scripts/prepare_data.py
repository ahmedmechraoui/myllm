"""Download and preprocess datasets.

Usage:
    python scripts/prepare_data.py                     # downloads tiny shakespeare
    python scripts/prepare_data.py --dataset shakespeare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from myllm.dataset.utils import download_shakespeare  # noqa: E402
from myllm.dataset.utils import clean_text, split_text  # noqa: E402


def prepare_shakespeare(data_dir: Path) -> None:
    """Download + clean + split tiny shakespeare."""
    raw = download_shakespeare(data_dir)
    text = clean_text(raw.read_text(encoding="utf-8"))
    train, val, test = split_text(text, val_frac=0.1, test_frac=0.0)
    (data_dir / "train.txt").write_text(train, encoding="utf-8")
    (data_dir / "val.txt").write_text(val, encoding="utf-8")
    print(f"[prepare_data] shakespeare: {len(train)} train chars, {len(val)} val chars")


def main() -> int:
    ap = argparse.ArgumentParser(description="Download and preprocess datasets.")
    ap.add_argument("--dataset", type=str, default="shakespeare")
    ap.add_argument("--data_dir", type=str, default="./data")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "shakespeare":
        prepare_shakespeare(data_dir)
    else:
        print(f"[prepare_data] unknown dataset: {args.dataset}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
