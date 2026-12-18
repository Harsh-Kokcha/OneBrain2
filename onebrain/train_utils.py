"""Small training utilities shared by the policy and world-model trainers."""
from __future__ import annotations

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn


def warmup_cosine(optimizer, warmup: int, total: int, min_ratio: float = 0.05):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * p))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def infinite(loader):
    while True:
        yield from loader


def random_shift(images: torch.Tensor, pad: int) -> torch.Tensor:
    """DrQ-style augmentation: replicate-pad then random crop back. images uint8 (B,3,H,W)."""
    if pad <= 0:
        return images
    b, _, h, w = images.shape
    x = F.pad(images.float(), (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (b,))
    oy = torch.randint(0, 2 * pad + 1, (b,))
    out = torch.stack([x[i, :, oy[i]: oy[i] + h, ox[i]: ox[i] + w] for i in range(b)])
    return out.round().to(torch.uint8)


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


class EMA:
    """Exponential moving average of the *trainable* parameters only (cheap with LoRA)."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for n, p in model.named_parameters():
            if n in self.shadow:
                self.shadow[n].lerp_(p.detach(), 1 - self.decay)

    @contextmanager
    def applied(self, model: nn.Module):
        backup = {}
        params = dict(model.named_parameters())
        for n, s in self.shadow.items():
            backup[n] = params[n].detach().clone()
            params[n].data.copy_(s)
        try:
            yield
        finally:
            for n, b in backup.items():
                params[n].data.copy_(b)
