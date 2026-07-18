"""Dataset subpackage.

The torch-free utilities (``utils``) are imported eagerly. The
torch-dependent dataset classes (``shakespeare``, ``text_dataset``,
``instruction_dataset``) and the dataloader are imported lazily via
``__getattr__`` so that ``import myllm.dataset`` works without torch.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# ``utils`` is torch-free.
from .utils import (
    SHAKESPEARE_URL,
    clean_text,
    download_shakespeare,
    download_url,
    ensure_dir,
    split_text,
    token_stats,
)

if TYPE_CHECKING:
    from .shakespeare import ShakespeareDataset
    from .text_dataset import TextDataset
    from .instruction_dataset import InstructionDataset, InstructionExample
    from .dataloader import make_dataloader, collate_fn

__all__ = [
    "ShakespeareDataset",
    "download_shakespeare",
    "TextDataset",
    "InstructionDataset",
    "InstructionExample",
    "make_dataloader",
    "collate_fn",
    # torch-free utils:
    "SHAKESPEARE_URL",
    "clean_text",
    "download_url",
    "ensure_dir",
    "split_text",
    "token_stats",
]


def __getattr__(name: str):
    import importlib
    _map = {
        "ShakespeareDataset": "myllm.dataset.shakespeare",
        "TextDataset": "myllm.dataset.text_dataset",
        "InstructionDataset": "myllm.dataset.instruction_dataset",
        "InstructionExample": "myllm.dataset.instruction_dataset",
        "make_dataloader": "myllm.dataset.dataloader",
        "collate_fn": "myllm.dataset.dataloader",
    }
    if name in _map:
        mod = importlib.import_module(_map[name])
        return getattr(mod, name)
    raise AttributeError(f"module 'myllm.dataset' has no attribute {name!r}")
