"""Short-term and long-term memory store.

Short-term memory: a rolling window of the last N conversation turns,
kept in-process.

Long-term memory: a sqlite-backed store of *summarised* chunks (or raw
memorable facts). Retrieval is by recency (default) and a simple
keyword-overlap relevance score (no extra deps).

The summarisation hook is a callable that takes the full short-term
history and returns a short string. The caller (e.g. the AssistantAgent)
is responsible for invoking the LLM to produce summaries; this module
just stores them.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional


@dataclass
class Memory:
    """A single memory record."""

    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Memory":
        return cls(**d)


class MemoryStore:
    """Rolling short-term memory + persistent long-term store.

    Args:
        db_path: Path to the sqlite file for long-term memory. ``None`` keeps
            long-term memory in-memory only.
        short_term_window: Max number of recent turns to keep in short-term.
    """

    def __init__(
        self,
        db_path: Optional[str | Path] = None,
        short_term_window: int = 16,
    ) -> None:
        self.short_term_window = int(short_term_window)
        self.short_term: List[Memory] = []
        self.long_term_in_memory: List[Memory] = []  # used when no db
        self.db_path = Path(db_path) if db_path else None
        if self.db_path is not None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT,
                    content TEXT,
                    timestamp REAL,
                    tags TEXT,
                    metadata TEXT
                )
                """
            )
            self._conn.commit()
        else:
            self._conn = None

    # ----- short-term -----

    def add_short_term(self, role: str, content: str, **kwargs) -> Memory:
        """Append a turn to short-term memory (trims to window)."""
        m = Memory(role=role, content=content, **kwargs)
        self.short_term.append(m)
        if len(self.short_term) > self.short_term_window:
            # Drop oldest.
            self.short_term = self.short_term[-self.short_term_window :]
        return m

    def get_short_term(self, n: Optional[int] = None) -> List[Memory]:
        """Return the last ``n`` short-term memories (or all if None)."""
        if n is None or n >= len(self.short_term):
            return list(self.short_term)
        return list(self.short_term[-n:])

    # ----- long-term -----

    def add_long_term(self, memory: Memory) -> None:
        """Persist a memory to the long-term store."""
        if self._conn is not None:
            self._conn.execute(
                "INSERT INTO memories (role, content, timestamp, tags, metadata) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    memory.role,
                    memory.content,
                    memory.timestamp,
                    json.dumps(memory.tags),
                    json.dumps(memory.metadata),
                ),
            )
            self._conn.commit()
        else:
            self.long_term_in_memory.append(memory)

    def get_long_term(
        self,
        query: Optional[str] = None,
        limit: int = 10,
    ) -> List[Memory]:
        """Retrieve long-term memories, optionally filtered by keyword overlap.

        Relevance is a simple Jaccard-style score on whitespace tokens. This
        is deliberately lightweight — for production use a real embedder.
        """
        rows: List[Memory] = []
        if self._conn is not None:
            cur = self._conn.execute(
                "SELECT role, content, timestamp, tags, metadata FROM memories ORDER BY timestamp DESC"
            )
            for r in cur.fetchall():
                rows.append(
                    Memory(
                        role=r[0],
                        content=r[1],
                        timestamp=r[2],
                        tags=json.loads(r[3]) if r[3] else [],
                        metadata=json.loads(r[4]) if r[4] else {},
                    )
                )
        else:
            rows = list(self.long_term_in_memory)
        if query:
            q = set(query.lower().split())
            scored = []
            for m in rows:
                tokens = set(m.content.lower().split())
                if not tokens:
                    continue
                score = len(q & tokens) / len(q | tokens)
                if score > 0:
                    scored.append((score, m))
            scored.sort(key=lambda x: (-x[0], -x[1].timestamp))
            rows = [m for _, m in scored[:limit]]
        else:
            rows = rows[:limit]
        return rows

    # ----- summarisation hook -----

    def summarise_if_needed(
        self,
        summarise_fn: Callable[[List[Memory]], str],
        min_turns: int = 8,
    ) -> Optional[str]:
        """If short-term memory is large, summarise and move to long-term.

        Args:
            summarise_fn: A callable that takes a list of memories and
                returns a short string summary.
            min_turns: Only summarise if short-term has at least this many turns.

        Returns:
            The summary string, or None if no summarisation was done.
        """
        if len(self.short_term) < min_turns:
            return None
        summary = summarise_fn(self.short_term)
        if summary:
            self.add_long_term(
                Memory(role="summary", content=summary, tags=["summary"])
            )
            # Keep only the most recent ~half of short-term.
            keep = max(2, self.short_term_window // 2)
            self.short_term = self.short_term[-keep:]
        return summary

    def reset(self) -> None:
        """Clear short-term memory (long-term store is left intact)."""
        self.short_term.clear()

    def clear_all(self) -> None:
        """Wipe both short-term and long-term memory."""
        self.short_term.clear()
        if self._conn is not None:
            self._conn.execute("DELETE FROM memories")
            self._conn.commit()
        else:
            self.long_term_in_memory.clear()
