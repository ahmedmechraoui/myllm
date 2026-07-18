"""Dataset utility helpers: cleaning, splitting, token statistics, downloaders.

This module is intentionally torch-free so that scripts which only need
data preparation (e.g. ``scripts/prepare_data.py``) can run without torch
installed.
"""

from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Tuple

import requests


# Canonical tiny shakespeare URL (Karpathy's char-rnn repo).
SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)


def clean_text(text: str) -> str:
    """Normalise whitespace and strip control characters.

    Does not lowercase or remove punctuation — useful for both pretraining
    and instruction data.
    """
    # Replace Windows line endings, normalise tabs.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse runs of blank lines into a single blank line.
    lines = [ln.rstrip() for ln in text.split("\n")]
    out: List[str] = []
    blank_run = 0
    for ln in lines:
        if ln.strip() == "":
            blank_run += 1
            if blank_run <= 1:
                out.append("")
        else:
            blank_run = 0
            out.append(ln)
    return "\n".join(out).strip() + "\n"


def split_text(
    text: str,
    val_frac: float = 0.05,
    test_frac: float = 0.0,
    seed: int = 1337,
) -> Tuple[str, str, str]:
    """Split a long text into train / val / test by *character* fraction.

    For tiny shakespeare this is the canonical split used by nanoGPT.
    """
    n = len(text)
    n_val = int(n * val_frac)
    n_test = int(n * test_frac)
    # deterministic — no shuffle needed for character splits.
    train = text[: n - n_val - n_test]
    val = text[n - n_val - n_test : n - n_test]
    test = text[n - n_test :]
    return train, val, test


def token_stats(token_ids: Iterable[int]) -> Counter:
    """Return a ``Counter`` of token frequencies for the given id stream."""
    return Counter(int(t) for t in token_ids)


def download_url(url: str, dest: str | Path, timeout: float = 30.0) -> Path:
    """Download ``url`` to ``dest`` using ``requests``.

    Skips the download if ``dest`` already exists and is non-empty.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"[download] {url} -> {dest}")
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def ensure_dir(path: str | Path) -> Path:
    """Make sure ``path`` exists (creating parents as needed)."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def download_shakespeare(data_dir: str | Path = "./data") -> Path:
    """Download tiny shakespeare into ``data_dir/input.txt``.

    Torch-free — safe to call from data preparation scripts.
    """
    data_dir = ensure_dir(data_dir)
    return download_url(SHAKESPEARE_URL, data_dir / "input.txt")
