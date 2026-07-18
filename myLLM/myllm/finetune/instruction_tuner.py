"""InstructionTuner: a thin Trainer subclass for instruction/conversation data.

The main differences vs the base :class:`Trainer` are:

* The dataset is :class:`InstructionDataset` (loss only on response tokens).
* The default eval computes both loss and token-accuracy on responses.
* Optionally applies LoRA before training.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import DataLoader

from ..config import Config, LoRAConfig
from ..model.transformer import GPTModel
from .lora import apply_lora_to_model, merge_lora
from ..training.trainer import Trainer
from ..training.metrics import perplexity, token_accuracy


class InstructionTuner(Trainer):
    """Trainer subclass for instruction tuning with optional LoRA."""

    def __init__(
        self,
        model: GPTModel,
        config: Config,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        lora_config: Optional[LoRAConfig] = None,
        device: Optional[torch.device] = None,
        **kwargs,
    ) -> None:
        # Inject LoRA before the parent trainer freezes params etc.
        if lora_config is not None and lora_config.enabled:
            apply_lora_to_model(model, lora_config)
        super().__init__(
            model=model,
            config=config,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            **kwargs,
        )
        self.lora_config = lora_config

    @torch.no_grad()
    def evaluate(self, max_batches: Optional[int] = None):
        """Override to report response-only accuracy."""
        if self.val_loader is None:
            return self.last_eval
        self.model.eval()
        total_loss, total_acc, n = 0.0, 0.0, 0
        for x, y in self.val_loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=self.use_amp,
            ):
                logits = self.model(x)
                if isinstance(logits, tuple):
                    logits = logits[0]
            from ..training.metrics import compute_loss
            loss = compute_loss(logits, y).item()
            acc = token_accuracy(logits, y, ignore_index=-100)
            total_loss += loss
            total_acc += acc
            n += 1
            if max_batches is not None and n >= max_batches:
                break
        avg_loss = total_loss / max(1, n)
        self.last_eval = {
            "loss": avg_loss,
            "ppl": perplexity(avg_loss),
            "acc": total_acc / max(1, n),
        }
        if self.best_val_loss is None or avg_loss < self.best_val_loss:
            self.best_val_loss = avg_loss
        self.model.train()
        return self.last_eval

    def merge_for_inference(self) -> None:
        """Merge LoRA adapters into the base weights for zero-overhead use."""
        if self.lora_config is not None and self.lora_config.enabled:
            merge_lora(self.model)
