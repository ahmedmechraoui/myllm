"""Device selection: cuda > mps > cpu.

Usage:
    device = pick_device("auto")  # or "cuda", "mps", "cpu"
"""

from __future__ import annotations

import os
from typing import Union

import torch


def pick_device(spec: str = "auto") -> torch.device:
    """Return a ``torch.device`` for the given spec.

    Args:
        spec: One of:
            * ``"auto"`` — pick CUDA if available, else MPS, else CPU.
            * ``"cuda"`` / ``"cuda:0"`` — explicit CUDA.
            * ``"mps"`` — Apple Silicon GPU.
            * ``"cpu"`` — CPU.

    Returns:
        ``torch.device`` — and prints which device was chosen.
    """
    spec = (spec or "auto").lower()
    if spec == "auto":
        if torch.cuda.is_available():
            dev = torch.device("cuda")
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
            and torch.backends.mps.is_built()
        ):
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    elif spec.startswith("cuda"):
        if not torch.cuda.is_available():
            print(f"[device] CUDA requested but unavailable — falling back to CPU")
            dev = torch.device("cpu")
        else:
            dev = torch.device(spec)
    elif spec == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            print(f"[device] MPS requested but unavailable — falling back to CPU")
            dev = torch.device("cpu")
        else:
            dev = torch.device("mps")
    elif spec == "cpu":
        dev = torch.device("cpu")
    else:
        # Allow any string torch accepts (e.g. "cuda:1").
        try:
            dev = torch.device(spec)
        except RuntimeError:
            dev = torch.device("cpu")
    print(f"[device] using {dev}")
    return dev


def device_capability(device: Union[str, torch.device]) -> dict:
    """Return a dict describing the device's capabilities (for logging)."""
    device = torch.device(device) if not isinstance(device, torch.device) else device
    info = {"device": str(device), "type": device.type}
    if device.type == "cuda":
        idx = device.index or 0
        info["name"] = torch.cuda.get_device_name(idx)
        info["capability"] = torch.cuda.get_device_capability(idx)
        info["bf16_supported"] = torch.cuda.is_bf16_supported(idx)
    elif device.type == "mps":
        info["name"] = "Apple Silicon (MPS)"
        info["bf16_supported"] = True
    else:
        info["name"] = "CPU"
        info["bf16_supported"] = False
    return info
