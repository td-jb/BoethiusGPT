"""Portable device, dtype, LR schedule, and metrics helpers."""

from __future__ import annotations

import contextlib
import math
import random
from typing import Iterator

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def select_amp_dtype(device: torch.device, requested: str = "auto") -> torch.dtype | None:
    if requested == "float32":
        return None
    if requested == "bfloat16":
        return torch.bfloat16
    if requested == "float16":
        return torch.float16
    if requested != "auto":
        raise ValueError(f"Unknown dtype {requested!r}")

    if device.type == "cuda":
        # Ampere (RTX 3060) and newer natively support bf16 without a GradScaler
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    # Default to float32 on MPS/CPU for reliability on tiny models; override with --dtype bfloat16
    return None


@contextlib.contextmanager
def autocast_ctx(device: torch.device, amp_dtype: torch.dtype | None) -> Iterator[None]:
    if amp_dtype is None:
        yield
        return
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
        yield


def get_lr_scale(
    step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
    schedule: str = "cosine",
    stable_frac: float = 0.8,
) -> float:
    """Return a multiplier in [min_lr_ratio, 1.0] (or ramping from 0 during warmup)."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)

    if schedule == "cosine":
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    if schedule == "wsd":
        # Warmup -> Stable plateau -> linear Decay cooldown
        decay_start = max(warmup_steps, int(total_steps * stable_frac))
        if step < decay_start:
            return 1.0
        progress = (step - decay_start) / max(1, total_steps - decay_start)
        progress = min(max(progress, 0.0), 1.0)
        return 1.0 - (1.0 - min_lr_ratio) * progress

    raise ValueError(f"Unknown LR schedule {schedule!r}; expected 'cosine' or 'wsd'")


def nats_to_bpb(loss_nats: float, bytes_per_token: float) -> float:
    """Convert average per-token cross-entropy (nats) to bits-per-byte (bpb)."""
    if bytes_per_token <= 0.0:
        return float("nan")
    return loss_nats / (math.log(2.0) * bytes_per_token)
