"""Deterministic random seeding and automatic CUDA/CPU device selection."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Automatically detect CUDA GPU availability and fall back cleanly to CPU."""
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def describe_device(device: Optional[torch.device] = None) -> str:
    """Return a concise human-readable hardware summary."""
    dev = device or get_device()
    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else 0
        name = torch.cuda.get_device_name(idx)
        return f"CUDA GPU ({name})"
    return "CPU"
