"""
Tokenizer HTTP service for myLLM Lab.

A tiny zero-dependency HTTP server (Python stdlib only) that exposes the real
byte-level BPE tokenizer from the myLLM project so the Next.js web UI can
encode / decode / train / inspect it live.

Runs on port 3500. Started by the dev environment via `bun run dev` (see
package.json script). All endpoints return JSON.

Endpoints:
  GET  /health
  GET  /vocab                       -> { size, special_tokens, sample }
  POST /encode   {text}             -> { ids, tokens, n_bytes }
  POST /decode   {ids}              -> { text }
  POST /train    {text, vocab_size} -> trains a fresh BPE on the given text
  GET  /specials                   -> { tokens: [...] }
  OPTIONS *                        -> CORS preflight
"""

from __future__ import annotations

import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# Make the myLLM package importable.
HERE = os.path.dirname(os.path.abspath(__file__))
MYLLM_ROOT = os.path.normpath(os.path.join(HERE, "..", "..", "myLLM"))
sys.path.insert(0, MYLLM_ROOT)

from myllm.tokenizer.bpe import BPETokenizer  # noqa: E402
from myllm.tokenizer import special_tokens as st  # noqa: E402

PORT = 3500
DEFAULT_VOCAB_PATH = os.path.join(MYLLM_ROOT, "data", "vocab.json")

# Hold the active tokenizer in memory. Start with tiny vocab; upgrade to a
# trained one if it exists on disk.
_tokenizer: BPETokenizer | None = None


def get_tokenizer() -> BPETokenizer:
    global _tokenizer
    if _tokenizer is None:
        if os.path.exists(DEFAULT_VOCAB_PATH):
            try:
                _tokenizer = BPETokenizer.load(DEFAULT_VOCAB_PATH)
            except Exception:
                _tokenizer = BPETokenizer.tiny()
        else:
            _tokenizer = BPETokenizer.tiny()
    return _tokenizer


def set_tokenizer(tok: BPETokenizer) -> None:
    global _tokenizer
    _tokenizer = tok


class Handler(BaseHTTPRequestHandler):
    server_version = "myLLM-Tokenizer/1.0"

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Type", "application/json")

    def _json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self._cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        if length == 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def do_OPTIONS(self):  # noqa: N802
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):  # noqa: N802
        path = self.path.split("?")[0]
        try:
            if path == "/health":
                self._json({"ok": True, "service": "tokenizer", "port": PORT})
            elif path == "/vocab":
                tok = get_tokenizer()
                sample = list(tok.vocab.items())[:12]
                self._json({
                    "size": len(tok.vocab),
                    "n_merges": len(tok.merges),
                    "specials": st.SPECIAL_TOKENS,
                    "sample": [{"token": k, "id": v} for k, v in sample],
                })
            elif path == "/specials":
                self._json({
                    "tokens": [
                        {"name": n, "text": getattr(st, n), "id": getattr(st, n + "_ID") if hasattr(st, n + "_ID") else None}
                        for n in ["PAD", "EOS", "BOS", "UNK", "INSTRUCTION", "RESPONSE", "SYSTEM"]
                        if hasattr(st, n)
                    ]
                })
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": str(e), "trace": traceback.format_exc()}, 500)

    def do_POST(self):  # noqa: N802
        path = self.path.split("?")[0]
        try:
            body = self._read_body()
            if path == "/encode":
                text = str(body.get("text", ""))[:5000]
                tok = get_tokenizer()
                ids = tok.encode(text)
                # Build a human-readable token view (decoded per id).
                tokens = []
                for i, tid in enumerate(ids[:200]):
                    try:
                        piece = tok.decode([tid])
                    except Exception:
                        piece = "�"
                    tokens.append({"id": tid, "piece": piece})
                self._json({
                    "ids": ids[:200],
                    "n_ids": len(ids),
                    "n_bytes": len(text.encode("utf-8")),
                    "tokens": tokens,
                })
            elif path == "/decode":
                ids = body.get("ids", [])
                if not isinstance(ids, list):
                    self._json({"error": "ids must be a list"}, 400)
                    return
                ids = [int(i) for i in ids if isinstance(i, (int, float))][:5000]
                tok = get_tokenizer()
                text = tok.decode(ids)
                self._json({"text": text, "n_ids": len(ids)})
            elif path == "/train":
                text = str(body.get("text", ""))
                vocab_size = int(body.get("vocab_size", 500))
                vocab_size = max(50, min(vocab_size, 8000))
                if len(text) < 20:
                    self._json({"error": "need at least 20 chars to train"}, 400)
                    return
                tok = BPETokenizer()
                # train() expects an iterable of documents (strings). Split the
                # input on newlines so each line is treated as a document.
                docs = [d for d in text.split("\n") if d.strip()]
                if len(docs) == 0:
                    docs = [text]
                tok.train(docs, vocab_size=vocab_size)
                set_tokenizer(tok)
                # Persist so other requests use it.
                try:
                    os.makedirs(os.path.dirname(DEFAULT_VOCAB_PATH), exist_ok=True)
                    tok.save(DEFAULT_VOCAB_PATH)
                except Exception:
                    pass
                # merges is a list of (a, b) pairs (rank-ordered).
                sample_merges = [list(m) if isinstance(m, (list, tuple)) else [str(m)]
                                 for m in list(tok.merges)[:8]]
                self._json({
                    "vocab_size": len(tok.vocab),
                    "n_merges": len(tok.merges),
                    "sample_merges": sample_merges,
                })
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:
            self._json({"error": str(e), "trace": traceback.format_exc()}, 500)

    def log_message(self, fmt, *args):  # quieter logs
        sys.stderr.write("[tokenizer] %s - %s\n" % (self.address_string(), fmt % args))


def main():
    # Warm up the tokenizer so the first request is fast.
    get_tokenizer()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"[tokenizer-service] listening on http://0.0.0.0:{PORT}", flush=True)
    print(f"[tokenizer-service] myLLM root: {MYLLM_ROOT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[tokenizer-service] shutting down", flush=True)


if __name__ == "__main__":
    main()
