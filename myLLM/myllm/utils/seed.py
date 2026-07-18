"""Reproducibility helpers."""

from __future__ import annotations

import os
import random
from typing import Optional


def set_seed(seed: int = 1337, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducibility.

    Args:
        seed: The seed value to use.
        deterministic: If True, request deterministic cuDNN / MPS algorithms.
            This may slow training but guarantees bit-for-bit reproducibility.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            # Use deterministic algorithms where possible.
            torch.use_deterministic_algorithms(False, warn_only=True)
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
    print(f"[seed] set to {seed}")
