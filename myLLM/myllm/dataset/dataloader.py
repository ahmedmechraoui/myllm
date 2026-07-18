"""Efficient DataLoader construction and collate function."""

from __future__ import annotations

from typing import Optional

from torch.utils.data import DataLoader, Dataset

from ..tokenizer.base import Tokenizer


def collate_fn(batch, pad_id: int = 0):
    """Collate variable-length ``(x, y)`` pairs by right-padding to the
    longest sequence in the batch.

    Args:
        batch: List of ``(x, y)`` tuples of ``torch.Tensor``.
        pad_id: Token id used to pad ``x``. ``y`` is padded with ``-100``
            so cross-entropy ignores padded positions.
    """
    xs = [item[0] for item in batch]
    ys = [item[1] for item in batch]
    max_len = max(x.size(0) for x in xs)
    # Pad.
    import torch
    x_batch = torch.full((len(xs), max_len), pad_id, dtype=torch.long)
    y_batch = torch.full((len(ys), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        x_batch[i, : x.size(0)] = x
        y_batch[i, : y.size(0)] = y
    return x_batch, y_batch


def make_dataloader(
    dataset: Dataset,
    batch_size: int,
    tokenizer: Optional[Tokenizer] = None,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    drop_last: bool = True,
):
    """Build a ``DataLoader`` with the project's :func:`collate_fn`.

    The collate function right-pads with ``tokenizer.pad_id`` (or 0) and
    ``-100`` for targets.
    """
    pad_id = tokenizer.pad_id if tokenizer is not None else 0
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        collate_fn=lambda b: collate_fn(b, pad_id=pad_id),
    )
