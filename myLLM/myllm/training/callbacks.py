"""Training callbacks (called at hooks by the Trainer).

Callbacks let you compose behaviours — checkpointing, logging, early
stopping, plot generation — without tangling them into the Trainer.

Hook contract (all optional; override only what you need):

* ``on_train_begin(trainer)``
* ``on_step_end(trainer)``
* ``on_eval_end(trainer)``
* ``on_train_end(trainer)``
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, List, Optional

from .metrics import perplexity


class Callback:
    """Base callback. Subclass and override the hooks you need."""

    def on_train_begin(self, trainer) -> None: ...
    def on_step_end(self, trainer) -> None: ...
    def on_eval_end(self, trainer) -> None: ...
    def on_train_end(self, trainer) -> None: ...


class CallbackList(Callback):
    """Compose multiple callbacks."""

    def __init__(self, callbacks: Optional[List[Callback]] = None) -> None:
        self.callbacks: List[Callback] = callbacks or []

    def add(self, cb: Callback) -> None:
        self.callbacks.append(cb)

    def on_train_begin(self, trainer) -> None:
        for cb in self.callbacks:
            cb.on_train_begin(trainer)

    def on_step_end(self, trainer) -> None:
        for cb in self.callbacks:
            cb.on_step_end(trainer)

    def on_eval_end(self, trainer) -> None:
        for cb in self.callbacks:
            cb.on_eval_end(trainer)

    def on_train_end(self, trainer) -> None:
        for cb in self.callbacks:
            cb.on_train_end(trainer)


class LoggerCallback(Callback):
    """Pretty-print training progress to stdout and a JSONL log file."""

    def __init__(self, log_path: Optional[str | Path] = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.log_path.open("a", encoding="utf-8")
        else:
            self._fh = None
        self._t0 = time.time()

    def on_step_end(self, trainer) -> None:
        if trainer.step % trainer.config.train.log_interval != 0:
            return
        lr = trainer.scheduler.get_lr() if trainer.scheduler else trainer.config.train.lr
        loss = trainer.last_loss
        elapsed = time.time() - self._t0
        msg = (
            f"step {trainer.step:>6d}/{trainer.config.train.max_iters}  "
            f"loss {loss:8.4f}  lr {lr:.2e}  "
            f"t/step {(elapsed / max(1, trainer.step)):.3f}s"
        )
        print(msg, flush=True)
        if self._fh is not None:
            self._fh.write(
                json.dumps(
                    {
                        "step": trainer.step,
                        "loss": loss,
                        "lr": lr,
                        "elapsed": elapsed,
                    }
                )
                + "\n"
            )
            self._fh.flush()

    def on_eval_end(self, trainer) -> None:
        m = trainer.last_eval
        ppl = perplexity(m.get("loss", float("inf")))
        msg = (
            f"[eval] step {trainer.step:>6d}  "
            f"val_loss {m.get('loss', float('nan')):8.4f}  "
            f"val_ppl {ppl:8.2f}  val_acc {m.get('acc', 0.0):.3f}"
        )
        print(msg, flush=True)
        if self._fh is not None:
            self._fh.write(
                json.dumps(
                    {
                        "step": trainer.step,
                        "eval": True,
                        "val_loss": m.get("loss"),
                        "val_ppl": ppl,
                        "val_acc": m.get("acc"),
                    }
                )
                + "\n"
            )
            self._fh.flush()

    def on_train_end(self, trainer) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


class CheckpointCallback(Callback):
    """Save model + optimizer + scheduler state every ``save_interval`` steps."""

    def __init__(self, save_interval: int, checkpoint_dir: str | Path) -> None:
        self.save_interval = int(save_interval)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def on_step_end(self, trainer) -> None:
        if self.save_interval <= 0:
            return
        if trainer.step > 0 and trainer.step % self.save_interval == 0:
            trainer.save_checkpoint(self.checkpoint_dir / f"step_{trainer.step}.pt")

    def on_eval_end(self, trainer) -> None:
        # Track best checkpoint by val loss.
        if not hasattr(trainer, "best_val_loss") or trainer.best_val_loss is None:
            return
        if trainer.last_eval.get("loss", float("inf")) <= trainer.best_val_loss:
            trainer.save_checkpoint(self.checkpoint_dir / "best.pt", is_best=True)

    def on_train_end(self, trainer) -> None:
        trainer.save_checkpoint(self.checkpoint_dir / "final.pt")


class EarlyStopping(Callback):
    """Stop training if val loss hasn't improved in ``patience`` evals."""

    def __init__(self, patience: int = 5, min_delta: float = 0.0) -> None:
        self.patience = max(1, int(patience))
        self.min_delta = float(min_delta)
        self._best = float("inf")
        self._wait = 0

    def on_eval_end(self, trainer) -> None:
        v = trainer.last_eval.get("loss", float("inf"))
        if v < self._best - self.min_delta:
            self._best = v
            self._wait = 0
        else:
            self._wait += 1
            if self._wait >= self.patience:
                print(f"[early-stopping] no improvement for {self.patience} evals — stopping")
                trainer.stop_requested = True


class LossPlotter(Callback):
    """Plot training loss to a PNG using matplotlib (imported lazily)."""

    def __init__(self, out_path: str | Path, update_interval: int = 100) -> None:
        self.out_path = Path(out_path)
        self.update_interval = int(update_interval)
        self.history: List[dict] = []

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
        ax.set_xlabel("step")
        ax.set_ylabel("loss")
        ax.set_title("Training loss")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(self.out_path, dpi=120)
        plt.close(fig)
        print(f"[loss-plotter] wrote {self.out_path}")
