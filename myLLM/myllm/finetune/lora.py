"""LoRA: Low-Rank Adaptation of Linear layers.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021).

Math
----
Given a frozen linear layer ``W`` of shape ``(out, in)``, LoRA replaces
its forward pass with:

    y = W x + (alpha / r) * B @ A x

where:
* ``A`` is a trainable ``(r, in)`` matrix, initialised with Kaiming-uniform.
* ``B`` is a trainable ``(out, r)`` matrix, initialised with zeros.
* ``r`` is the rank (typically 4–64).
* ``alpha`` is a scaling factor; the effective scaling is ``alpha / r``.

Because ``B`` starts at zero, the initial delta is zero, so the layer
behaves exactly like the pretrained one at step 0. Only ``A`` and ``B``
are updated during fine-tuning; ``W`` is frozen.

For inference, the deltas can be *merged* into ``W`` (``W += alpha/r * B @ A``)
so there is zero runtime overhead.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence

import torch
import torch.nn as nn

from ..config import LoRAConfig


class LoRALinear(nn.Module):
    """A ``nn.Linear`` augmented with a low-rank adaptation.

    The base weight is frozen (``requires_grad=False``); only ``A`` and
    ``B`` are trainable.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = int(r)
        self.alpha = int(alpha)
        self.scaling = self.alpha / float(self.r)
        in_f = base.in_features
        out_f = base.out_features
        # A: (in_f, r) — initialised Kaiming-uniform.
        self.lora_A = nn.Linear(in_f, r, bias=False)
        # B: (r, out_f) — initialised to zeros.
        self.lora_B = nn.Linear(r, out_f, bias=False)
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Forward path: y = base(x) + scaling * B(A(x)).
        self.merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.merged:
            return self.base(x)
        base_out = self.base(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x)))
        return base_out + self.scaling * lora_out

    # ----- merge / unmerge -----

    def merge(self) -> None:
        """Fold the LoRA delta into the base weight (zero-overhead inference)."""
        if self.merged:
            return
        with torch.no_grad():
            delta = (
                self.lora_B.weight @ self.lora_A.weight
            ) * self.scaling  # (out, in)
            self.base.weight.add_(delta)
        self.merged = True

    def unmerge(self) -> None:
        """Reverse :meth:`merge` — subtract the delta back out."""
        if not self.merged:
            return
        with torch.no_grad():
            delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
            self.base.weight.sub_(delta)
        self.merged = False


def _match_any(name: str, targets: Sequence[str]) -> bool:
    """Return True if ``name`` ends with any of ``targets`` (or contains it
    after a ``.``)."""
    for t in targets:
        if name == t or name.endswith("." + t):
            return True
    return False


def apply_lora_to_model(
    model: nn.Module,
    config: LoRAConfig,
    verbose: bool = True,
) -> List[str]:
    """Inject :class:`LoRALinear` adapters into ``model``.

    Targets ``nn.Linear`` modules whose *name* matches any of
    ``config.target_modules`` (e.g. ``"q_proj"``). The base weights are
    frozen; only LoRA params become trainable.

    Args:
        model: The model to modify (in place).
        config: LoRA hyper-parameters.
        verbose: Print a summary.

    Returns:
        The list of fully-qualified module names that got an adapter.
    """
    if not config.enabled:
        return []
    modified: List[str] = []
    # Collect names first to avoid mutating during iteration.
    candidates: List[tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and _match_any_simple(name, config.target_modules):
            candidates.append((name, mod))
    # Replace each in-place by swapping the parent's attribute.
    for full_name, mod in candidates:
        parent, attr = _resolve_parent(model, full_name)
        lora_layer = LoRALinear(
            base=mod,
            r=config.r,
            alpha=config.alpha,
            dropout=config.dropout,
        )
        setattr(parent, attr, lora_layer)
        modified.append(full_name)
    # Freeze everything that isn't a LoRA param.
    for n, p in model.named_parameters():
        p.requires_grad = ("lora_A" in n) or ("lora_B" in n)
    if verbose:
        n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_total = sum(p.numel() for p in model.parameters())
        print(
            f"[LoRA] injected {len(modified)} adapters: {modified[:5]}{'...' if len(modified) > 5 else ''}"
        )
        print(
            f"[LoRA] trainable params: {n_trainable/1e6:.3f}M / {n_total/1e6:.2f}M "
            f"({100.0 * n_trainable / max(1, n_total):.3f}%)"
        )
    return modified


def _match_any_simple(name: str, targets: Sequence[str]) -> bool:
    """True if any target string appears as a dotted suffix of ``name``."""
    for t in targets:
        if name == t or name.endswith("." + t):
            return True
    return False


def _resolve_parent(root: nn.Module, full_name: str) -> tuple[nn.Module, str]:
    """Walk a dotted module path and return ``(parent_module, attr_name)``."""
    parts = full_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    return parent, parts[-1]


def merge_lora(model: nn.Module) -> None:
    """Call :meth:`LoRALinear.merge` on every LoRA adapter in ``model``."""
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.merge()


def unmerge_lora(model: nn.Module) -> None:
    """Call :meth:`LoRALinear.unmerge` on every LoRA adapter in ``model``."""
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.unmerge()
