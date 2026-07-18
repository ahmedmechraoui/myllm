"""Fine-tuning subpackage: LoRA, instruction tuner, conversation.

Imports of torch-dependent modules (lora, instruction_tuner) are deferred
to ``__getattr__`` so that importing :mod:`myllm.finetune.conversation`
(which is torch-free) doesn't pull in torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # type-checkers see the real types
    from .lora import LoRALinear, apply_lora_to_model, merge_lora, unmerge_lora
    from .instruction_tuner import InstructionTuner
    from .conversation import Conversation, Message

__all__ = [
    "LoRALinear",
    "apply_lora_to_model",
    "merge_lora",
    "unmerge_lora",
    "InstructionTuner",
    "Conversation",
    "Message",
]


# Names whose underlying module requires torch.
_LAZY = {
    "LoRALinear": ("myllm.finetune.lora", "LoRALinear"),
    "apply_lora_to_model": ("myllm.finetune.lora", "apply_lora_to_model"),
    "merge_lora": ("myllm.finetune.lora", "merge_lora"),
    "unmerge_lora": ("myllm.finetune.lora", "unmerge_lora"),
    "InstructionTuner": ("myllm.finetune.instruction_tuner", "InstructionTuner"),
    "Conversation": ("myllm.finetune.conversation", "Conversation"),
    "Message": ("myllm.finetune.conversation", "Message"),
}


def __getattr__(name: str):
    """Lazy-import submodules on first attribute access."""
    if name in _LAZY:
        import importlib
        mod_name, attr = _LAZY[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr)
    raise AttributeError(f"module 'myllm.finetune' has no attribute {name!r}")
