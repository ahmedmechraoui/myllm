"""Naive quantization helpers using torch's built-in dynamic quantization.

For real inference speedups with int4/int8 you'd use specialized kernels
(bitsandbytes, GPTQ, etc.). The helpers here are educational and let you
shrink a model's memory footprint via PyTorch's built-in
``torch.ao.quantization.quantize_dynamic``.
"""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


def dynamic_quantize_linear(
    model: nn.Module,
    qconfig_spec: dict | None = None,
    dtype: torch.dtype = torch.qint8,
) -> nn.Module:
    """Apply torch dynamic quantization to ``nn.Linear`` layers.

    Args:
        model: The model to quantize (returns a *new* quantized model).
        qconfig_spec: Which module types to quantize (default: ``{nn.Linear}``).
        dtype: Quantized dtype — ``torch.qint8`` (default) or ``torch.float16``.

    Returns:
        A quantized copy of ``model``.
    """
    if qconfig_spec is None:
        qconfig_spec = {nn.Linear}
    try:
        return torch.ao.quantization.quantize_dynamic(
            model, qconfig_spec, dtype=dtype
        )
    except Exception as e:
        print(f"[quantize] dynamic quantization failed: {e}")
        return model


def quantize_model_int8(model: nn.Module) -> nn.Module:
    """Shortcut: dynamic int8 quantization of all Linear layers."""
    return dynamic_quantize_linear(model, dtype=torch.qint8)


def quantize_model_fp16(model: nn.Module) -> nn.Module:
    """Shortcut: dynamic fp16 quantization of all Linear layers."""
    return dynamic_quantize_linear(model, dtype=torch.float16)


def report_size(model: nn.Module) -> dict:
    """Return a dict with parameter count and estimated fp32 size in MB."""
    n = sum(p.numel() for p in model.parameters())
    return {
        "n_params": n,
        "fp32_mb": n * 4 / 1e6,
        "fp16_mb": n * 2 / 1e6,
        "int8_mb": n / 1e6,
    }
