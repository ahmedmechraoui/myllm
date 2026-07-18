"""The main Trainer class.

Features
--------
* AdamW optimizer with weight-decay-aware param groups.
* Cosine LR schedule with linear warmup.
* Gradient accumulation (effective batch = batch_size * grad_accum_steps).
* Mixed precision via ``torch.amp.autocast`` (fp16 on CUDA, bf16 on CUDA/MPS).
* Gradient clipping (``torch.nn.utils.clip_grad_norm_``).
* Periodic evaluation on a held-out val split.
* Checkpoint save/load with resume support.
* Callbacks for logging / checkpointing / early stopping / plotting.

The Trainer is intentionally agnostic to dataset type — any
``torch.utils.data.DataLoader`` yielding ``(x, y)`` batches works.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Union

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import Config, TrainConfig
from ..model.transformer import GPTModel
from ..model.utils import latest_checkpoint
from .callbacks import Callback, CallbackList, CheckpointCallback, LoggerCallback
from .metrics import evaluate_batch, perplexity, token_accuracy
from .optimizers import build_optimizer
from .schedulers import CosineSchedulerWithWarmup


class Trainer:
    """Orchestrates the training loop.

    Attributes:
        model: The model under training.
        config: Top-level :class:`Config`.
        train_loader: DataLoader yielding ``(x, y)`` training batches.
        val_loader: Optional DataLoader for evaluation.
        optimizer: AdamW (or injected) optimizer.
        scheduler: LR scheduler (cosine + warmup).
        step: Current global step (after grad-accum aggregation).
        callbacks: :class:`CallbackList` invoked at hooks.
        stop_requested: Set by callbacks (e.g. EarlyStopping) to stop.
    """

    def __init__(
        self,
        model: GPTModel,
        config: Config,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[CosineSchedulerWithWarmup] = None,
        device: Optional[Union[str, torch.device]] = None,
        callbacks: Optional[list[Callback]] = None,
    ) -> None:
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader

        # Device selection.
        from ..utils.device import pick_device
        self.device = torch.device(device) if device is not None else pick_device(config.device)
        self.model.to(self.device)

        # dtype / AMP setup.
        self.amp_dtype = self._resolve_amp_dtype(config.train.dtype, config.train.amp)
        self.use_amp = config.train.amp and self.amp_dtype is not None
        # GradScaler is only needed for fp16 (bf16 doesn't need scaling).
        self.scaler: Optional[torch.cuda.amp.GradScaler] = None
        if self.use_amp and self.amp_dtype == torch.float16:
            try:
                self.scaler = torch.cuda.amp.GradScaler()
            except AttributeError:
                self.scaler = None

        # Optimizer + scheduler.
        self.optimizer = optimizer or build_optimizer(
            model,
            lr=config.train.lr,
            weight_decay=config.train.weight_decay,
            beta1=config.train.beta1,
            beta2=config.train.beta2,
        )
        self.scheduler = scheduler or CosineSchedulerWithWarmup(
            self.optimizer,
            warmup_iters=config.train.warmup_iters,
            max_iters=config.train.max_iters,
            lr=config.train.lr,
            min_lr=config.train.min_lr,
        )

        # State.
        self.step = 0
        self.micro_step = 0  # increments per forward; resets every grad_accum
        self.last_loss = float("nan")
        self.last_eval: Dict[str, float] = {"loss": float("nan"), "ppl": float("nan"), "acc": 0.0}
        self.best_val_loss: Optional[float] = None
        self.stop_requested = False

        # Callbacks.
        cb_list = callbacks if callbacks else self._default_callbacks()
        self.callbacks = CallbackList(cb_list)

    # ---------------------------------------------------------------------
    # Setup helpers
    # ---------------------------------------------------------------------

    def _resolve_amp_dtype(self, dtype_name: str, amp: bool):
        """Return a torch dtype for autocast, or None if AMP disabled."""
        if not amp:
            return None
        if dtype_name == "float16":
            return torch.float16
        if dtype_name == "bfloat16":
            return torch.bfloat16
        return None

    def _default_callbacks(self) -> list[Callback]:
        """If the caller didn't pass any callbacks, install sensible defaults."""
        cbs: list[Callback] = [
            LoggerCallback(log_path=str(Path(self.config.train.checkpoint_dir) / "train.log")),
            CheckpointCallback(
                save_interval=self.config.train.save_interval,
                checkpoint_dir=self.config.train.checkpoint_dir,
            ),
        ]
        try:
            cbs.append(
                LossPlotterLazy(
                    out_path=Path(self.config.train.checkpoint_dir) / "loss.png",
                    update_interval=self.config.train.log_interval,
                )
            )
        except Exception:
            pass
        return cbs

    # ---------------------------------------------------------------------
    # Loop
    # ---------------------------------------------------------------------

    def train(self) -> Dict[str, Any]:
        """Run the training loop and return a metrics summary."""
        self.callbacks.on_train_begin(self)
        self.model.train()

        train_iter = iter(self.train_loader)
        t0 = time.time()

        while self.step < self.config.train.max_iters and not self.stop_requested:
            # Gather a batch (loop the loader if exhausted).
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(self.train_loader)
                x, y = next(train_iter)

            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            loss = self._forward_backward(x, y)

            self.micro_step += 1
            if self.micro_step >= self.config.train.grad_accum_steps:
                self._optimizer_step()
                self.micro_step = 0
                self.step += 1
                self.last_loss = float(loss)
                self.callbacks.on_step_end(self)

                # Eval + checkpoint hooks.
                if (
                    self.config.train.eval_interval > 0
                    and self.step % self.config.train.eval_interval == 0
                    and self.val_loader is not None
                ):
                    self.evaluate()
                    self.callbacks.on_eval_end(self)

        self.callbacks.on_train_end(self)
        return {
            "steps": self.step,
            "final_loss": self.last_loss,
            "best_val_loss": self.best_val_loss,
            "elapsed_sec": time.time() - t0,
        }

    def _forward_backward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """One micro-batch forward/backward, returning the scalar loss."""
        self.optimizer.zero_grad(set_to_none=True)
        if self.use_amp:
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.amp_dtype,
                enabled=True,
            ):
                logits, loss = self.model(x, targets=y)
            # Scale for fp16 only.
            if self.scaler is not None:
                self.scaler.scale(loss / self.config.train.grad_accum_steps).backward()
            else:
                (loss / self.config.train.grad_accum_steps).backward()
        else:
            logits, loss = self.model(x, targets=y)
            (loss / self.config.train.grad_accum_steps).backward()
        return loss.detach()

    def _optimizer_step(self) -> None:
        """Apply gradient clipping + optimizer step + scheduler step."""
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        if self.config.train.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.train.grad_clip
            )
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.scheduler.step()
        # Zero grads *after* step (so they're available for logging if needed).
        self.optimizer.zero_grad(set_to_none=True)

    # ---------------------------------------------------------------------
    # Eval
    # ---------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, max_batches: Optional[int] = None) -> Dict[str, float]:
        """Evaluate on ``val_loader`` and update ``self.last_eval``."""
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
            # ``evaluate_batch`` is itself @torch.no_grad; calling it inside
            # another no_grad context is a no-op. We use it for a tidy API.
            m = evaluate_batch(self.model, x, y) if False else _eval_metrics(logits, y)
            total_loss += m["loss"]
            total_acc += m["acc"]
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

    # ---------------------------------------------------------------------
    # Checkpointing
    # ---------------------------------------------------------------------

    def save_checkpoint(self, path: str | Path, is_best: bool = False) -> None:
        """Save model + optimizer + scheduler + step to ``path``."""
        from ..model.utils import save_pretrained
        save_pretrained(
            self.model,
            path,
            extra={
                "step": self.step,
                "best_val_loss": self.best_val_loss,
                "config": asdict(self.config),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict() if self.scheduler else None,
                "is_best": is_best,
            },
        )

    def load_checkpoint(self, path: str | Path) -> Dict[str, Any]:
        """Load model + optimizer + scheduler + step from ``path``."""
        from ..model.utils import load_pretrained
        extra = load_pretrained(self.model, path, map_location=self.device)
        self.step = extra.get("step", 0)
        self.best_val_loss = extra.get("best_val_loss")
        if "optimizer" in extra:
            try:
                self.optimizer.load_state_dict(extra["optimizer"])
            except (ValueError, KeyError) as e:
                print(f"[load_checkpoint] optimizer state mismatch: {e}")
        if "scheduler" in extra and extra["scheduler"] and self.scheduler is not None:
            self.scheduler.load_state_dict(extra["scheduler"])
        print(f"[load_checkpoint] resumed at step {self.step} from {path}")
        return extra

    def maybe_resume(self) -> bool:
        """If ``config.train.resume`` is True and a checkpoint exists, load it."""
        if not self.config.train.resume:
            return False
        ckpt = latest_checkpoint(self.config.train.checkpoint_dir)
        if ckpt is None:
            return False
        try:
            self.load_checkpoint(ckpt)
            return True
        except Exception as e:
            print(f"[maybe_resume] failed to resume from {ckpt}: {e}")
            return False


# Helper used by Trainer.evaluate (kept module-level to avoid pickling issues).
def _eval_metrics(logits, y):
    """Compute {loss, acc} for one batch (already under no_grad)."""
    from .metrics import compute_loss
    loss = compute_loss(logits, y).item()
    return {"loss": loss, "acc": token_accuracy(logits, y)}


# Late import wrapper to avoid hard matplotlib dependency in default callbacks.
class LossPlotterLazy(Callback):
    """Lazy-imports matplotlib so missing deps don't break training."""

    def __init__(self, out_path: Path, update_interval: int = 100) -> None:
        self.out_path = out_path
        self.update_interval = int(update_interval)
        self.history: list[dict] = []

    def on_step_end(self, trainer) -> None:
        if trainer.step % self.update_interval != 0:
            return
        self.history.append({"step": trainer.step, "loss": trainer.last_loss})

    def on_train_end(self, trainer) -> None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[loss-plotter] matplotlib not installed — skipping plot")
            return
        if not self.history:
            return
        xs = [h["step"] for h in self.history]
        ys = [h["loss"] for h in self.history]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(xs, ys, marker="o", markersize=2, linewidth=1)
        ax.set_xlabel("step"); ax.set_ylabel("loss")
        ax.set_title("Training loss"); ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.out_path, dpi=120)
        plt.close(fig)
        print(f"[loss-plotter] wrote {self.out_path}")
