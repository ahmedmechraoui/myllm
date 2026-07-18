"""Configuration objects for the myllm package.

All hyper-parameters are described by frozen dataclasses so that they can
be passed around safely and reloaded deterministically. Configs are loaded
from YAML files (see ``configs/`` directory).

The top-level :class:`Config` aggregates :class:`ModelConfig`,
:class:`TrainConfig`, and (for fine-tuning) :class:`LoRAConfig`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

try:
    import yaml  # PyYAML — required dependency
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "PyYAML is required to load configs. Install with `pip install pyyaml`."
    ) from e


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------


@dataclass
class ModelConfig:
    """Architecture hyper-parameters for the decoder-only Transformer.

    Attributes:
        vocab_size: Number of tokens in the vocabulary.
        block_size: Maximum sequence length (context window).
        n_layer: Number of Transformer blocks.
        n_head: Number of attention heads.
        n_embd: Embedding / hidden dimension.
        n_inner: Inner dimension of the SwiGLU FFN (typically ~4*n_embd).
        dropout: Residual / attention dropout probability.
        tie_embeddings: If True, share weights between input embedding and
            output LM head (parameter savings, common in small models).
        norm: ``"rmsnorm"`` or ``"layernorm"``.
        rotary_base: Base frequency for RoPE.
        rotary_pct: Fraction of head dimension that gets rotary encoding.
    """

    vocab_size: int = 256
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    n_inner: int = 512
    dropout: float = 0.0
    tie_embeddings: bool = True
    norm: str = "rmsnorm"
    rotary_base: float = 10000.0
    rotary_pct: float = 1.0

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )
        if self.n_head <= 0:
            raise ValueError("n_head must be positive")
        if self.block_size <= 0:
            raise ValueError("block_size must be positive")
        if self.norm not in {"rmsnorm", "layernorm"}:
            raise ValueError(f"unknown norm: {self.norm}")

    @property
    def head_dim(self) -> int:
        """Per-head dimension."""
        return self.n_embd // self.n_head

    @property
    def rotary_dim(self) -> int:
        """Number of dimensions per head that receive rotary encoding."""
        return int(self.head_dim * self.rotary_pct)


# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------


@dataclass
class TrainConfig:
    """Training-loop hyper-parameters."""

    dataset: str = "shakespeare"
    data_dir: str = "./data"
    data_file: Optional[str] = None

    batch_size: int = 12
    grad_accum_steps: int = 1
    max_iters: int = 2000
    warmup_iters: int = 100

    lr: float = 3.0e-3
    min_lr: float = 1.0e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    eval_interval: int = 200
    eval_iters: int = 50
    log_interval: int = 20
    save_interval: int = 500
    checkpoint_dir: str = "./checkpoints"

    dtype: str = "float32"   # float32 | bfloat16 | float16
    amp: bool = True
    seed: int = 1337

    # Resume from the latest checkpoint found in ``checkpoint_dir``.
    resume: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError(f"unknown dtype: {self.dtype}")


# ---------------------------------------------------------------------------
# LoRA configuration
# ---------------------------------------------------------------------------


@dataclass
class LoRAConfig:
    """Configuration for LoRA fine-tuning.

    Implements the low-rank adaptation of Hu et al. (2021):
    ``W' = W + (alpha/r) * B @ A`` where ``A`` is ``r x in_features`` and
    ``B`` is ``out_features x r``. ``A`` is initialised with Kaiming-uniform
    and ``B`` with zeros, so the initial delta is zero (training starts
    from the pretrained behaviour).
    """

    enabled: bool = True
    r: int = 8
    alpha: int = 16
    dropout: float = 0.0
    target_modules: tuple = ("q_proj", "k_proj", "v_proj", "o_proj")
    merge_for_inference: bool = True

    @property
    def scaling(self) -> float:
        """Effective LoRA scaling factor ``alpha / r``."""
        return self.alpha / float(self.r)


@dataclass
class FinetuneConfig:
    """Top-level config for fine-tuning (LoRA + base model)."""

    base: Dict[str, Any] = field(default_factory=dict)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = "auto"
    out_dir: str = "./checkpoints/lora"


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------


@dataclass
class Config:
    """Top-level configuration aggregating model + train (+ device + out_dir).

    A plain YAML file with ``model:``, ``train:``, ``device:`` and
    ``out_dir:`` top-level keys maps to this object.
    """

    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    device: str = "auto"
    out_dir: str = "./checkpoints"

    # ----- (de)serialisation -----

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        model_d = d.get("model", {}) or {}
        train_d = d.get("train", {}) or {}
        return cls(
            model=ModelConfig(**model_d),
            train=TrainConfig(**train_d),
            device=d.get("device", "auto"),
            out_dir=d.get("out_dir", "./checkpoints"),
        )

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "Config":
        """Load a Config from a YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls.from_dict(data)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    def to_yaml(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_finetune_yaml(cls, path: Union[str, Path]) -> "FinetuneConfig":
        """Load a fine-tune config (has ``base`` / ``lora`` / ``train``)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"config file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        lora = LoRAConfig(**(data.get("lora", {}) or {}))
        train = TrainConfig(**(data.get("train", {}) or {}))
        return FinetuneConfig(
            base=data.get("base", {}) or {},
            lora=lora,
            train=train,
            device=data.get("device", "auto"),
            out_dir=data.get("out_dir", "./checkpoints/lora"),
        )


def merge_model_config(base: ModelConfig, overrides: Dict[str, Any]) -> ModelConfig:
    """Return a new ModelConfig with ``overrides`` applied (shallow merge)."""
    new_kwargs = copy.deepcopy(asdict(base))
    for k, v in (overrides or {}).items():
        if k in new_kwargs:
            new_kwargs[k] = v
    return ModelConfig(**new_kwargs)
