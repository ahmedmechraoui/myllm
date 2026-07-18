"""Text generation: greedy & sampling, with optional KV-cache and streaming.

The high-level :func:`generate` function takes a model + a prompt and
returns a list of token ids; :func:`stream` yields them one at a time so
callers can print/stream them.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Union

import torch
import torch.nn as nn

from ..model.kv_cache import KVCache
from ..model.transformer import GPTModel
from .config import GenerationConfig
from .kv_cache_manager import KVCacheManager
from .sampler import (
    GreedySampler,
    RepetitionPenalty,
    Sampler,
    TemperatureSampler,
    TopKSampler,
    TopPSampler,
    sample_multinomial,
)


__all__ = ["GenerationConfig", "generate", "stream"]


def _apply_processors(
    processors: List[Sampler], logits: torch.Tensor, context_ids: torch.Tensor
) -> torch.Tensor:
    """Run all processors in order. The last processor may return ids."""
    out = logits
    for p in processors:
        out = p(out, context_ids)
    return out


@torch.no_grad()
def generate(
    model: GPTModel,
    prompt_ids: Sequence[int],
    config: Optional[GenerationConfig] = None,
    device: Optional[Union[str, torch.device]] = None,
    greedy: bool = False,
) -> List[int]:
    """Generate tokens following ``prompt_ids``.

    Args:
        model: A :class:`GPTModel`.
        prompt_ids: The prompt as a list of token ids.
        config: Generation hyper-parameters (defaults if None).
        device: Device to run on (defaults to model's device).
        greedy: If True, force argmax decoding (overrides config).

    Returns:
        The full token list (prompt + generated).
    """
    config = config or GenerationConfig()
    device = device or next(model.parameters()).device
    ids = list(prompt_ids)
    processors = config.build_processors(greedy=greedy)

    # Build KV cache if requested.
    cache_manager: Optional[KVCacheManager] = None
    if config.use_cache:
        cache_manager = KVCacheManager(
            n_layer=model.config.n_layer,
            block_size=model.config.block_size,
            dtype=next(model.parameters()).dtype,
            device=torch.device(device),
        )

    # --- Pre-fill the prompt. ---
    x = torch.tensor([ids], dtype=torch.long, device=device)
    if cache_manager is not None:
        # Run the whole prompt through once, capturing K/V for all positions.
        logits = model(x, kv_cache=cache_manager.cache)
        cache_manager.advance(len(ids))
    else:
        logits = model(x)
    # Last position's logits drive the first new token.
    next_logits = logits[:, -1:, :].squeeze(1)  # (1, vocab)
    context = torch.tensor([ids], dtype=torch.long, device=device)
    processed = _apply_processors(processors, next_logits, context)
    # If the last processor returned ids (greedy), use directly; else sample.
    if processed.shape == next_logits.shape:
        next_id = int(sample_multinomial(processed).item())
    else:
        next_id = int(processed.item())
    ids.append(next_id)

    # --- Autoregressive decode. ---
    for _ in range(config.max_new_tokens - 1):
        if config.eos_token_id is not None and next_id == config.eos_token_id:
            break
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        if cache_manager is not None:
            logits = model(x, kv_cache=cache_manager.cache)
            cache_manager.advance(1)
        else:
            # Re-feed the entire sequence each step (slow, no cache).
            full = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(full)
        next_logits = logits[:, -1:, :].squeeze(1)
        context = torch.tensor([ids], dtype=torch.long, device=device)
        processed = _apply_processors(processors, next_logits, context)
        if processed.shape == next_logits.shape:
            next_id = int(sample_multinomial(processed).item())
        else:
            next_id = int(processed.item())
        ids.append(next_id)

    return ids


@torch.no_grad()
def stream(
    model: GPTModel,
    prompt_ids: Sequence[int],
    config: Optional[GenerationConfig] = None,
    device: Optional[Union[str, torch.device]] = None,
    greedy: bool = False,
) -> Iterator[int]:
    """Yield generated token ids one at a time.

    Useful for chatbot-style streaming output.
    """
    config = config or GenerationConfig()
    device = device or next(model.parameters()).device
    ids = list(prompt_ids)
    processors = config.build_processors(greedy=greedy)

    cache_manager: Optional[KVCacheManager] = None
    if config.use_cache:
        cache_manager = KVCacheManager(
            n_layer=model.config.n_layer,
            block_size=model.config.block_size,
            dtype=next(model.parameters()).dtype,
            device=torch.device(device),
        )

    # Pre-fill.
    x = torch.tensor([ids], dtype=torch.long, device=device)
    if cache_manager is not None:
        logits = model(x, kv_cache=cache_manager.cache)
        cache_manager.advance(len(ids))
    else:
        logits = model(x)
    next_logits = logits[:, -1:, :].squeeze(1)
    context = torch.tensor([ids], dtype=torch.long, device=device)
    processed = _apply_processors(processors, next_logits, context)
    if processed.shape == next_logits.shape:
        next_id = int(sample_multinomial(processed).item())
    else:
        next_id = int(processed.item())
    yield next_id
    ids.append(next_id)

    for _ in range(config.max_new_tokens - 1):
        if config.eos_token_id is not None and next_id == config.eos_token_id:
            break
        x = torch.tensor([[next_id]], dtype=torch.long, device=device)
        if cache_manager is not None:
            logits = model(x, kv_cache=cache_manager.cache)
            cache_manager.advance(1)
        else:
            full = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(full)
        next_logits = logits[:, -1:, :].squeeze(1)
        context = torch.tensor([ids], dtype=torch.long, device=device)
        processed = _apply_processors(processors, next_logits, context)
        if processed.shape == next_logits.shape:
            next_id = int(sample_multinomial(processed).item())
        else:
            next_id = int(processed.item())
        yield next_id
        ids.append(next_id)
