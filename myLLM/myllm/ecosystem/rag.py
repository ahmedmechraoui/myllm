"""Simple Retrieval-Augmented Generation (RAG) knowledge base.

This is a deliberately lightweight, dependency-free RAG implementation:

* **Chunking**: split text on sentence boundaries with optional overlap.
* **Embedding**: a TF-IDF style vectoriser using a hashed bag-of-words
  representation. The hash dimension is configurable (default 2**14).
* **Retrieval**: cosine similarity (dense) over the hashed vectors.
* **Augmentation**: prepend the top-k chunks to the user's prompt as a
  "context" block.

For production use you'd swap the embedder for a real sentence-transformer
or an OpenAI embedding call — the interface stays the same.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


# A simple sentence boundary regex: split on . ! ? followed by whitespace.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def split_sentences(text: str) -> List[str]:
    """Split ``text`` into sentences (preserving punctuation)."""
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def chunk_text(
    text: str,
    max_words: int = 64,
    overlap_words: int = 16,
) -> List[str]:
    """Chunk ``text`` into overlapping passages of at most ``max_words`` words.

    Chunking on sentence boundaries keeps natural-language units intact
    where possible.
    """
    sentences = split_sentences(text)
    chunks: List[str] = []
    cur: List[str] = []
    cur_words = 0
    for s in sentences:
        words = s.split()
        if cur_words + len(words) > max_words and cur:
            chunks.append(" ".join(cur))
            # Keep overlap: carry the last ``overlap_words`` words forward.
            tail = " ".join(cur).split()[-overlap_words:]
            cur = [" ".join(tail)] if tail else []
            cur_words = len(tail)
        cur.append(s)
        cur_words += len(words)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


@dataclass
class Document:
    """A chunked piece of text with metadata."""

    id: str
    text: str
    source: str = ""
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Document":
        return cls(**d)


class HashingTfidf:
    """A simple hashed TF-IDF vectoriser (no sklearn dependency).

    Each document is embedded as a fixed-size dense float vector:

    * The token is hashed to an index in ``[0, dim)``.
    * The value is the term frequency.
    * IDF weighting is applied globally (computed lazily from the corpus).
    """

    def __init__(self, dim: int = 2**14) -> None:
        self.dim = int(dim)
        # Document frequency per index.
        self.df: List[int] = [0] * self.dim
        self.n_docs: int = 0
        self.idf: Optional[List[float]] = None

    def _tokenize(self, text: str) -> List[str]:
        # Lowercase + simple word split (no stopword removal).
        return re.findall(r"[a-z0-9]+", text.lower())

    def _hash(self, token: str) -> int:
        # 32-bit unsigned hash, mod dim.
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        return h % self.dim

    def embed(self, text: str, fit: bool = False) -> List[float]:
        """Embed ``text`` into a sparse->dense TF-IDF vector."""
        tokens = self._tokenize(text)
        if not tokens:
            return [0.0] * self.dim
        counts: Dict[int, int] = {}
        for t in tokens:
            idx = self._hash(t)
            counts[idx] = counts.get(idx, 0) + 1
        # Update document frequencies if fitting.
        if fit:
            for idx in counts:
                self.df[idx] += 1
            self.n_docs += 1
            self.idf = None  # invalidate cached idf
        # Compute TF (log-scaled).
        vec = [0.0] * self.dim
        for idx, c in counts.items():
            vec[idx] = 1.0 + math.log(c)
        # Apply IDF if available.
        idf = self._get_idf()
        for idx in counts:
            vec[idx] *= idf[idx]
        return vec

    def _get_idf(self) -> List[float]:
        if self.idf is None:
            n = max(1, self.n_docs)
            self.idf = [math.log((1 + n) / (1 + df)) + 1.0 for df in self.df]
        return self.idf

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)


class SimpleRAG:
    """A tiny TF-IDF-based RAG index.

    Usage:
        rag = SimpleRAG()
        rag.add_text(open("notes.txt").read(), source="notes.txt")
        docs = rag.search("how do I configure X?", top_k=3)
        prompt = rag.augment_prompt(user_prompt, top_k=3)
    """

    def __init__(self, dim: int = 2**14) -> None:
        self.embedder = HashingTfidf(dim=dim)
        self.documents: List[Document] = []
        self.vectors: List[List[float]] = []

    def add_text(
        self,
        text: str,
        source: str = "",
        max_words: int = 64,
        overlap_words: int = 16,
        metadata: Optional[Dict[str, str]] = None,
    ) -> List[Document]:
        """Chunk and index a text blob. Returns the added documents."""
        chunks = chunk_text(text, max_words=max_words, overlap_words=overlap_words)
        added: List[Document] = []
        for i, ch in enumerate(chunks):
            doc = Document(
                id=f"{source}#{i}" if source else f"doc#{len(self.documents)}",
                text=ch,
                source=source,
                metadata=dict(metadata or {}),
            )
            self.documents.append(doc)
            added.append(doc)
        # Re-fit embedder on full corpus (cheap; sparse).
        self._rebuild_index()
        return added

    def add_file(self, path: str | Path, **kwargs) -> List[Document]:
        """Convenience: read a file and call :meth:`add_text`."""
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        return self.add_text(text, source=str(p), **kwargs)

    def _rebuild_index(self) -> None:
        # Reset embedder stats and re-fit on all docs.
        self.embedder = HashingTfidf(dim=self.embedder.dim)
        # First pass: fit IDF.
        for d in self.documents:
            self.embedder.embed(d.text, fit=True)
        # Second pass: embed.
        self.vectors = [self.embedder.embed(d.text) for d in self.documents]

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """Return the top-k documents for ``query`` with their cosine scores."""
        if not self.documents:
            return []
        qv = self.embedder.embed(query)
        scored = [
            (doc, self.embedder.cosine(qv, v))
            for doc, v in zip(self.documents, self.vectors)
        ]
        scored.sort(key=lambda x: -x[1])
        return scored[:top_k]

    def augment_prompt(
        self,
        user_prompt: str,
        top_k: int = 3,
        header: str = "Relevant context:",
    ) -> str:
        """Prepend the top-k retrieved chunks to ``user_prompt``."""
        results = self.search(user_prompt, top_k=top_k)
        if not results:
            return user_prompt
        ctx = "\n\n".join(f"[{d.id}] {d.text}" for d, _ in results)
        return f"{header}\n{ctx}\n\n---\n\n{user_prompt}"

    def save(self, path: str | Path) -> None:
        """Persist the index (documents only — vectors are rebuilt on load)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "dim": self.embedder.dim,
                    "documents": [d.to_dict() for d in self.documents],
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def load(self, path: str | Path) -> None:
        """Load an index saved by :meth:`save`."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.embedder = HashingTfidf(dim=data.get("dim", 2**14))
        self.documents = [Document.from_dict(d) for d in data.get("documents", [])]
        self._rebuild_index()
