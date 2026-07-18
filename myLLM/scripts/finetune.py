"""Fine-tuning entry point (LoRA + instruction data).

Usage:
    python scripts/finetune.py --config configs/finetune_lora.yaml

Loads the base model + checkpoint, injects LoRA adapters, and trains on
an instruction JSONL file. If no real instruction file is present, a
tiny synthetic one is generated so the script still runs end-to-end.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from myllm.config import Config, FinetuneConfig, ModelConfig  # noqa: E402
from myllm.dataset.instruction_dataset import InstructionDataset, InstructionExample  # noqa: E402
from myllm.dataset.dataloader import make_dataloader  # noqa: E402
from myllm.finetune.instruction_tuner import InstructionTuner  # noqa: E402
from myllm.model.transformer import GPTModel  # noqa: E402
from myllm.model.utils import load_pretrained  # noqa: E402
from myllm.tokenizer import BPETokenizer  # noqa: E402
from myllm.utils.device import pick_device  # noqa: E402
from myllm.utils.seed import set_seed  # noqa: E402


def _ensure_instruction_file(path: Path) -> Path:
    """If ``path`` doesn't exist, write a tiny synthetic JSONL for smoke tests."""
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    examples = [
        InstructionExample(
            instruction="What is 2+2?",
            output="4",
        ),
        InstructionExample(
            instruction="Greet me.",
            output="Hello! How can I help you today?",
        ),
        InstructionExample(
            instruction="What is the capital of France?",
            output="The capital of France is Paris.",
        ),
    ]
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.__dict__) + "\n")
    print(f"[finetune] wrote synthetic instruction file to {path}")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description="LoRA fine-tune a myLLM model.")
    ap.add_argument("--config", type=str, required=True, help="Path to finetune YAML.")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--max_iters", type=int, default=None)
    args = ap.parse_args()

    fcfg = Config.from_finetune_yaml(args.config)
    if args.device is not None:
        fcfg.device = args.device
    if args.max_iters is not None:
        fcfg.train.max_iters = args.max_iters

    set_seed(fcfg.train.seed)
    device = pick_device(fcfg.device)

    # Load base model config + weights (if checkpoint exists).
    base_cfg_path = fcfg.base.get("config")
    base_ckpt = fcfg.base.get("checkpoint")
    if base_cfg_path:
        base_full = Config.from_yaml(base_cfg_path)
        model_cfg = base_full.model
    else:
        # Fall back to a tiny model config.
        model_cfg = ModelConfig()

    # Tokenizer.
    data_dir = Path(fcfg.train.data_dir)
    vocab_path = data_dir / "vocab.json"
    if vocab_path.exists():
        tokenizer = BPETokenizer.from_file(str(vocab_path))
    else:
        tokenizer = BPETokenizer.tiny()
    model_cfg.vocab_size = tokenizer.vocab_size
    print(f"[finetune] tokenizer vocab_size={tokenizer.vocab_size}")

    # Model.
    model = GPTModel(model_cfg)

    # Load pretrained weights (if checkpoint present).
    if base_ckpt and Path(base_ckpt).exists():
        try:
            load_pretrained(model, base_ckpt, map_location="cpu")
            print(f"[finetune] loaded base checkpoint from {base_ckpt}")
        except Exception as e:
            print(f"[finetune] could not load base checkpoint: {e}")
    else:
        print(f"[finetune] no base checkpoint at {base_ckpt} — training from scratch (LoRA still injected)")

    # Dataset.
    data_file = Path(fcfg.train.data_file or (data_dir / "alpaca.jsonl"))
    _ensure_instruction_file(data_file)
    examples = [
        InstructionExample.from_dict(json.loads(ln))
        for ln in data_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    # Split 90/10.
    n_val = max(1, len(examples) // 10)
    train_examples = examples[:-n_val]
    val_examples = examples[-n_val:]
    train_ds = InstructionDataset(
        tokenizer=tokenizer,
        examples=train_examples,
        block_size=model_cfg.block_size,
    )
    val_ds = InstructionDataset(
        tokenizer=tokenizer,
        examples=val_examples,
        block_size=model_cfg.block_size,
    )
    train_loader = make_dataloader(train_ds, batch_size=fcfg.train.batch_size, tokenizer=tokenizer)
    val_loader = make_dataloader(val_ds, batch_size=fcfg.train.batch_size, tokenizer=tokenizer)

    # Build a top-level Config the Trainer expects.
    top_cfg = Config(model=model_cfg, train=fcfg.train, device=fcfg.device, out_dir=fcfg.out_dir)
    # We don't want to resume mid-finetune from a base checkpoint dir.
    top_cfg.train.resume = False

    tuner = InstructionTuner(
        model=model,
        config=top_cfg,
        train_loader=train_loader,
        val_loader=val_loader,
        lora_config=fcfg.lora,
        device=device,
    )
    summary = tuner.train()
    print(f"[finetune] done: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
