"""Training and evaluation loops, optimizer and learning-rate schedule."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW. Biases, LayerNorm parameters, the [CLS] token and positional embeddings
    are excluded from weight decay, as is standard for Transformers."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name in {"cls_token", "pos_embed"}:
            no_decay.append(param)
        else:
            decay.append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.999))


def build_scheduler(
    optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.01
) -> LambdaLR:
    """Linear warm-up followed by cosine decay, stepped once per iteration."""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR | None,
    device: torch.device,
    grad_clip: float | None = None,
    desc: str = "train",
) -> dict[str, float]:
    model.train()
    # Accumulate on the device so the GPU is not forced to sync every step.
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    seen = 0
    pbar = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for step, (images, targets) in enumerate(pbar):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.detach() * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum()
        seen += targets.size(0)
        if step % 50 == 0:
            pbar.set_postfix(
                loss=f"{total_loss.item() / seen:.4f}",
                acc=f"{correct.item() / seen:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
            )
    return {"loss": total_loss.item() / seen, "acc": correct.item() / seen}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> dict[str, float]:
    model.eval()
    total_loss = torch.zeros((), device=device)
    correct = torch.zeros((), device=device)
    seen = 0
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        total_loss += criterion(logits, targets) * targets.size(0)
        correct += (logits.argmax(dim=1) == targets).sum()
        seen += targets.size(0)
    return {"loss": total_loss.item() / seen, "acc": correct.item() / seen}


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (predictions, targets, softmax probabilities) for a whole loader, on CPU."""
    model.eval()
    preds, targets, probs = [], [], []
    for images, y in loader:
        p = model(images.to(device)).softmax(dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(dim=1))
        targets.append(y)
    return torch.cat(preds), torch.cat(targets), torch.cat(probs)
