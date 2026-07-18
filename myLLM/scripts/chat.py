"""Interactive CLI chatbot with memory + RAG + tools.

Usage:
    python scripts/chat.py
    python scripts/chat.py --checkpoint checkpoints/small/best.pt
    python scripts/chat.py --plugins plugins/

If no checkpoint is available, the chat runs in *stub mode*: the assistant
echoes your input and demonstrates tool calling. This is intentional so
you can explore the ecosystem wiring before training a model.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from myllm.config import Config, ModelConfig  # noqa: E402
from myllm.ecosystem.assistant import AssistantAgent  # noqa: E402
from myllm.ecosystem.memory import MemoryStore  # noqa: E402
from myllm.ecosystem.plugins import load_plugins  # noqa: E402
from myllm.ecosystem.rag import SimpleRAG  # noqa: E402
from myllm.ecosystem.tools import ToolRegistry  # noqa: E402
from myllm.inference import GenerationConfig  # noqa: E402
from myllm.tokenizer import BPETokenizer  # noqa: E402


def try_load_model(checkpoint: str | None) -> tuple:
    """Try to load (model, tokenizer) from a checkpoint. Returns (None, None) on failure."""
    if checkpoint is None or not Path(checkpoint).exists():
        return None, None
    try:
        # Lazy-import torch-dependent modules so the script can run in stub mode
        # even if torch isn't installed.
        from myllm.model.transformer import GPTModel
        from myllm.model.utils import load_pretrained
        # Try to find a sibling config + vocab.
        ckpt_path = Path(checkpoint)
        cfg_path = ckpt_path.parent / "config.yaml"
        if cfg_path.exists():
            cfg = Config.from_yaml(cfg_path)
            model_cfg = cfg.model
        else:
            model_cfg = ModelConfig()
        # Tokenizer.
        vocab = ckpt_path.parent / "vocab.json"
        if vocab.exists():
            tok = BPETokenizer.from_file(str(vocab))
        else:
            tok = BPETokenizer.tiny()
        model_cfg.vocab_size = tok.vocab_size
        model = GPTModel(model_cfg)
        load_pretrained(model, ckpt_path, map_location="cpu")
        model.eval()
        return model, tok
    except Exception as e:
        print(f"[chat] could not load checkpoint {checkpoint}: {e}")
        return None, None


def main() -> int:
    ap = argparse.ArgumentParser(description="myLLM interactive chatbot.")
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--plugins", type=str, default=str(ROOT / "plugins"))
    ap.add_argument(
        "--rag_dir",
        type=str,
        default=None,
        help="Directory of text files to index for RAG (optional).",
    )
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    args = ap.parse_args()

    model, tokenizer = try_load_model(args.checkpoint)
    if model is None:
        print("[chat] running in STUB mode (no checkpoint loaded).")

    # Build ecosystem components.
    registry = ToolRegistry()
    pm = load_plugins(registry=registry, plugin_dir=args.plugins)
    rag = SimpleRAG()
    if args.rag_dir:
        for p in Path(args.rag_dir).glob("*.txt"):
            rag.add_file(p)
        print(f"[chat] indexed {len(rag.documents)} chunks from {args.rag_dir}")
    memory = MemoryStore(db_path=str(ROOT / "data" / "chat_memory.sqlite"))

    agent = AssistantAgent(
        model=model,
        tokenizer=tokenizer,
        memory=memory,
        rag=rag,
        tools=registry,
        generation_config=GenerationConfig(
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=1.1,
        ),
    )

    print("\n=== myLLM chatbot ===")
    print(f"Tools: {registry.list()}")
    print("Type your message and press Enter. 'quit' or Ctrl-D to exit.\n")

    while True:
        try:
            user = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye!")
            break
        if not user:
            continue
        if user.lower() in {"quit", "exit", ":q"}:
            break
        reply = agent.respond(user)
        print(f"assistant> {reply}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
