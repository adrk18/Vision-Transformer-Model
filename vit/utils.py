"""Helpers: reproducibility, device selection, config and checkpoint I/O."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(preferred: str | None = "auto") -> torch.device:
    """CUDA if available, then Apple Silicon (MPS), then CPU."""
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: dict[str, Any], **extra: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": config, **extra}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    """Rebuild a VisionTransformer from a checkpoint saved by ``train.py``.

    Returns ``(model, checkpoint_dict)`` with the model in eval mode on ``device``.
    """
    from .model import VisionTransformer

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = VisionTransformer(**ckpt["config"]["model"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt


class AverageMeter:
    """Tracks a running, sample-weighted average."""

    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += value * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.sum / max(self.count, 1)
