"""Utility helpers for the model subpackage.

Includes parameter counting, checkpoint save/load and gradient clipping.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch
import torch.nn as nn


def count_parameters(model: nn.Module, only_trainable: bool = True) -> int:
    """Return the total number of (trainable) parameters of ``model``."""
    return sum(
        p.numel()
        for p in model.parameters()
        if (p.requires_grad or not only_trainable)
    )


def format_param_count(n: int) -> str:
    """Human-readable parameter count (e.g. ``"12.34M"``)."""
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.2f}M"
    if n >= 1e3:
        return f"{n / 1e3:.2f}K"
    return str(n)


def clip_grad_norm(
    model: nn.Module, max_norm: float
) -> float:
    """Wrapper around ``torch.nn.utils.clip_grad_norm_`` that returns the
    pre-clipping total norm as a float.
    """
    total = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    return float(total)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def save_pretrained(
    model: nn.Module,
    path: Union[str, Path],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model weights + optional metadata to ``path``.

    Args:
        model: The model to save.
        path: Destination file (e.g. ``checkpoints/best.pt``).
        extra: Optional dict of extra fields (config, optimizer state, step…).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"state_dict": model.state_dict()}
    if extra is not None:
        payload["extra"] = extra
    torch.save(payload, path)
    print(f"[save_pretrained] wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def load_pretrained(
    model: nn.Module,
    path: Union[str, Path],
    map_location: Any = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """Load weights saved by :func:`save_pretrained` into ``model``.

    Returns the ``extra`` dict if present (else ``{}``).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=False)
    state = payload["state_dict"] if isinstance(payload, dict) and "state_dict" in payload else payload
    missing, unexpected = model.load_state_dict(state, strict=strict)
    if missing:
        print(f"[load_pretrained] missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[load_pretrained] unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")
    return payload.get("extra", {}) if isinstance(payload, dict) else {}


def latest_checkpoint(checkpoint_dir: Union[str, Path]) -> Optional[Path]:
    """Return the newest ``*.pt`` file in ``checkpoint_dir`` (or None)."""
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None
    candidates = sorted(checkpoint_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime)
    return candidates[-1] if candidates else None
