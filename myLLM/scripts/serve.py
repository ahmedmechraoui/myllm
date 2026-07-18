"""FastAPI server exposing chat / generate / health / memory / rag endpoints.

Usage:
    python scripts/serve.py
    python scripts/serve.py --host 0.0.0.0 --port 8000 --checkpoint checkpoints/small/best.pt

If no checkpoint is available, the server runs in *stub mode*: chat
endpoints echo the prompt and run tools, but no model inference happens.
The RAG and memory endpoints work regardless of model availability.

Streaming chat uses Server-Sent Events (SSE): ``POST /chat`` with
``{"stream": true}`` returns ``text/event-stream`` chunks.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Lazy FastAPI import — provide a helpful error if missing.
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
except ImportError as e:  # pragma: no cover
    print(
        "FastAPI is required to run the server. Install with `pip install fastapi uvicorn`."
    )
    raise

from myllm.config import Config, ModelConfig  # noqa: E402
from myllm.ecosystem.assistant import AssistantAgent  # noqa: E402
from myllm.ecosystem.memory import MemoryStore  # noqa: E402
from myllm.ecosystem.plugins import load_plugins  # noqa: E402
from myllm.ecosystem.rag import SimpleRAG  # noqa: E402
from myllm.ecosystem.tools import ToolRegistry  # noqa: E402
from myllm.inference import GenerationConfig  # noqa: E402
from myllm.tokenizer import BPETokenizer  # noqa: E402


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    message: str
    stream: bool = False
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9
    max_new_tokens: int = 128


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 80
    temperature: float = 0.8
    top_k: int = 40
    top_p: float = 0.9


class RagAddRequest(BaseModel):
    text: str
    source: str = "api"


class RagSearchRequest(BaseModel):
    query: str
    top_k: int = 3


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def build_app(
    checkpoint: Optional[str] = None,
    plugins_dir: Optional[str] = None,
) -> FastAPI:
    """Build the FastAPI app. Loads model + ecosystem components."""
    app = FastAPI(title="myLLM server", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Try to load the model. ---
    model = None
    tokenizer = None
    if checkpoint and Path(checkpoint).exists():
        try:
            # Lazy-import torch-dependent modules so the server can start
            # (in stub mode) even without torch installed.
            from myllm.model.transformer import GPTModel
            from myllm.model.utils import load_pretrained
            ckpt_path = Path(checkpoint)
            cfg_path = ckpt_path.parent / "config.yaml"
            model_cfg = Config.from_yaml(cfg_path).model if cfg_path.exists() else ModelConfig()
            vocab = ckpt_path.parent / "vocab.json"
            tokenizer = BPETokenizer.from_file(str(vocab)) if vocab.exists() else BPETokenizer.tiny()
            model_cfg.vocab_size = tokenizer.vocab_size
            model = GPTModel(model_cfg)
            load_pretrained(model, ckpt_path, map_location="cpu")
            model.eval()
            print(f"[serve] loaded checkpoint {checkpoint}")
        except Exception as e:
            print(f"[serve] failed to load checkpoint: {e} — running in stub mode")
            model = None
            tokenizer = None
    else:
        print("[serve] no checkpoint provided — running in stub mode")

    # --- Ecosystem components (shared across requests). ---
    registry = ToolRegistry()
    if plugins_dir:
        load_plugins(registry=registry, plugin_dir=plugins_dir)
    rag = SimpleRAG()
    memory = MemoryStore(db_path=str(ROOT / "data" / "serve_memory.sqlite"))
    agent = AssistantAgent(
        model=model,
        tokenizer=tokenizer,
        memory=memory,
        rag=rag,
        tools=registry,
        generation_config=GenerationConfig(),
    )

    # Stash on app state for endpoints.
    app.state.agent = agent
    app.state.rag = rag
    app.state.memory = memory
    app.state.stub_mode = model is None

    # --- Endpoints ---

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "stub_mode": app.state.stub_mode,
            "tools": agent.tools.list(),
            "rag_docs": len(rag.documents),
        }

    @app.post("/generate")
    def generate(req: GenerateRequest) -> Dict[str, Any]:
        """Non-streaming generate."""
        if app.state.stub_mode:
            return {"text": agent._stub_reply(req.prompt), "stub": True}
        # Use the agent's model directly.
        ids = tokenizer.encode(req.prompt)
        from myllm.inference.generator import generate as gen_fn, GenerationConfig
        out_ids = gen_fn(
            model,
            ids,
            config=GenerationConfig(
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
            ),
        )
        new_ids = out_ids[len(ids):]
        return {"text": tokenizer.decode(new_ids, skip_special=True), "stub": False}

    @app.post("/chat")
    async def chat(req: ChatRequest):
        """Chat endpoint. If ``stream`` is True, returns SSE chunks."""
        if not req.stream:
            reply = agent.respond(req.message)
            return {"reply": reply, "stub": app.state.stub_mode}

        async def event_gen():
            # For simplicity, we generate the full reply then chunk it
            # char-by-char. A real implementation would stream tokens.
            reply = agent.respond(req.message)
            for i in range(0, len(reply), 4):
                chunk = reply[i : i + 4]
                yield f"data: {json.dumps({'chunk': chunk})}\n\n"
                await asyncio.sleep(0.01)
            yield f"data: {json.dumps({'done': True})}\n\n"

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/memory")
    def get_memory() -> Dict[str, Any]:
        msgs = agent.history()
        return {
            "short_term": [m.to_dict() for m in msgs],
            "long_term": [m.to_dict() for m in memory.get_long_term(limit=20)],
        }

    @app.post("/rag/add")
    def rag_add(req: RagAddRequest) -> Dict[str, Any]:
        docs = rag.add_text(req.text, source=req.source)
        return {"added": len(docs), "total": len(rag.documents)}

    @app.post("/rag/search")
    def rag_search(req: RagSearchRequest) -> Dict[str, Any]:
        results = rag.search(req.query, top_k=req.top_k)
        return {
            "results": [
                {"id": d.id, "text": d.text, "source": d.source, "score": s}
                for d, s in results
            ]
        }

    return app


def main() -> int:
    ap = argparse.ArgumentParser(description="myLLM FastAPI server.")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--checkpoint", type=str, default=None)
    ap.add_argument("--plugins", type=str, default=str(ROOT / "plugins"))
    args = ap.parse_args()

    app = build_app(checkpoint=args.checkpoint, plugins_dir=args.plugins)

    # Lazy uvicorn import.
    try:
        import uvicorn
    except ImportError:
        print("uvicorn is required to run the server. Install with `pip install uvicorn`.")
        return 1

    print(f"[serve] listening on http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
