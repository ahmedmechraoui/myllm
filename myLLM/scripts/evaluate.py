"""Evaluate a trained model: compute perplexity on val set and generate samples.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/small/best.pt
    python scripts/evaluate.py --checkpoint checkpoints/small/best.pt --sample "To be, or"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from myllm.config import Config, ModelConfig  # noqa: E402
from myllm.dataset.shakespeare import ShakespeareDataset  # noqa: E402
from myllm.dataset.dataloader import make_dataloader  # noqa: E402
from myllm.inference.generator import GenerationConfig, generate  # noqa: E402
from myllm.model.transformer import GPTModel  # noqa: E402
from myllm.model.utils import load_pretrained  # noqa: E402
from myllm.tokenizer import BPETokenizer  # noqa: E402
from myllm.training.metrics import compute_loss, perplexity, token_accuracy  # noqa: E402
from myllm.utils.device import pick_device  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate a myLLM checkpoint.")
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--device", type=str, default="auto")
    ap.add_argument("--max_batches", type=int, default=20)
    ap.add_argument("--sample", type=str, default=None, help="Optional prompt to sample from.")
    ap.add_argument("--max_new_tokens", type=int, default=80)
    args = ap.parse_args()

    device = pick_device(args.device)
    ckpt = Path(args.checkpoint)
    if not ckpt.exists():
        print(f"[evaluate] checkpoint not found: {ckpt}")
        return 1

    # Try to find sibling config + vocab.
    cfg_path = ckpt.parent / "config.yaml"
    if cfg_path.exists():
        cfg = Config.from_yaml(cfg_path)
        model_cfg = cfg.model
    else:
        model_cfg = ModelConfig()

    vocab = ckpt.parent / "vocab.json"
    tok = BPETokenizer.from_file(str(vocab)) if vocab.exists() else BPETokenizer.tiny()
    model_cfg.vocab_size = tok.vocab_size

    model = GPTModel(model_cfg)
    load_pretrained(model, ckpt, map_location="cpu")
    model.to(device).eval()

    # Build val dataset.
    val_ds = ShakespeareDataset(
        tokenizer=tok,
        block_size=model_cfg.block_size,
        split="val",
        data_dir=cfg.train.data_dir if cfg_path.exists() else "./data",
    )
    val_loader = make_dataloader(val_ds, batch_size=8, tokenizer=tok, shuffle=False)

    print(f"[evaluate] running on {min(args.max_batches, len(val_loader))} batches ...")
    total_loss, total_acc, n = 0.0, 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= args.max_batches:
                break
            x = x.to(device); y = y.to(device)
            logits = model(x)
            if isinstance(logits, tuple):
                logits = logits[0]
            loss = compute_loss(logits, y).item()
            acc = token_accuracy(logits, y)
            total_loss += loss
            total_acc += acc
            n += 1
    avg = total_loss / max(1, n)
    print(
        f"[evaluate] val_loss={avg:.4f}  val_ppl={perplexity(avg):.2f}  "
        f"val_acc={total_acc / max(1, n):.3f}"
    )

    if args.sample:
        ids = tok.encode(args.sample)
        out = generate(
            model,
            ids,
            config=GenerationConfig(
                max_new_tokens=args.max_new_tokens,
                temperature=0.8,
                top_k=40,
                top_p=0.9,
                repetition_penalty=1.1,
            ),
            device=device,
        )
        print("\n[sample]")
        print(tok.decode(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
