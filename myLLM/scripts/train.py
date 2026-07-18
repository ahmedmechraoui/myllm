"""Main training entry point.

Usage:
    python scripts/train.py --config configs/tiny.yaml
    python scripts/train.py --config configs/small.yaml --device cuda

This script wires together the model, tokenizer, dataset, and Trainer.
It is designed to be runnable on CPU even with the tiny config — it
should at least *start* training within a few seconds.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from myllm.config import Config  # noqa: E402
from myllm.dataset.shakespeare import ShakespeareDataset  # noqa: E402
from myllm.dataset.dataloader import make_dataloader  # noqa: E402
from myllm.model.transformer import GPTModel  # noqa: E402
from myllm.tokenizer import BPETokenizer  # noqa: E402
from myllm.training.trainer import Trainer  # noqa: E402
from myllm.utils.device import pick_device  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402


def build_tokenizer(data_dir: Path) -> BPETokenizer:
    """Load a trained vocab if present, else use the tiny pre-baked one."""
    vocab = data_dir / "vocab.json"
    if vocab.exists():
        print(f"[train] loading tokenizer from {vocab}")
        return BPETokenizer.from_file(str(vocab))
    print(f"[train] no vocab at {vocab} — using tiny pre-baked tokenizer (256+ specials)")
    return BPETokenizer.tiny()


def main() -> int:
    ap = argparse.ArgumentParser(description="Train a myLLM model.")
    ap.add_argument("--config", type=str, required=True, help="Path to a config YAML.")
    ap.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (auto|cuda|mps|cpu). Defaults to config.",
    )
    ap.add_argument(
        "--max_iters",
        type=int,
        default=None,
        help="Override config.train.max_iters (useful for smoke tests).",
    )
    args = ap.parse_args()

    config = Config.from_yaml(args.config)
    if args.device is not None:
        config.device = args.device
    if args.max_iters is not None:
        config.train.max_iters = args.max_iters

    set_seed(config.train.seed)

    # Resolve device.
    device = pick_device(config.device)

    # Tokenizer.
    data_dir = Path(config.train.data_dir)
    tokenizer = build_tokenizer(data_dir)
    # Override model vocab size to match tokenizer.
    config.model.vocab_size = tokenizer.vocab_size
    print(f"[train] tokenizer vocab_size={tokenizer.vocab_size}")

    # Datasets.
    train_ds = ShakespeareDataset(
        tokenizer=tokenizer,
        block_size=config.model.block_size,
        split="train",
        data_dir=data_dir,
    )
    val_ds = ShakespeareDataset(
        tokenizer=tokenizer,
        block_size=config.model.block_size,
        split="val",
        data_dir=data_dir,
    )
    print(f"[train] train_examples={len(train_ds)} val_examples={len(val_ds)}")

    train_loader = make_dataloader(
        train_ds,
        batch_size=config.train.batch_size,
        tokenizer=tokenizer,
        shuffle=True,
        drop_last=True,
        # pin_memory only helps on CUDA.
        pin_memory=(device.type == "cuda"),
    )
    val_loader = make_dataloader(
        val_ds,
        batch_size=config.train.batch_size,
        tokenizer=tokenizer,
        shuffle=False,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    # Model.
    model = GPTModel(config.model)

    # Trainer.
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
    )
    # Try to resume.
    trainer.maybe_resume()

    # Go!
    summary = trainer.train()
    print(f"[train] done: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
