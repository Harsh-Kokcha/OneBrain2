"""Frozen image encoders that map frames to a small grid of latent tokens.

DinoEncoder follows the DINO-WM recipe: a frozen DINOv2 gives patch features that are already
good for spatial reasoning, so the world model only has to learn dynamics, not perception.
Patch tokens are average-pooled to a `grid x grid` map to keep the dynamics model cheap.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DinoEncoder(nn.Module):
    def __init__(self, model_name: str = "facebook/dinov2-small", grid: int = 4, image_size: int = 224, **_):
        super().__init__()
        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(model_name).eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.grid, self.image_size = grid, image_size
        self.out_dim = self.model.config.hidden_size
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        h = self.model(pixel_values=x).last_hidden_state
        n_reg = getattr(self.model.config, "num_register_tokens", 0) or 0
        patches = h[:, 1 + n_reg:]                                # drop CLS (+ registers)
        side = int(patches.shape[1] ** 0.5)
        p = patches.transpose(1, 2).reshape(h.shape[0], -1, side, side)
        p = F.adaptive_avg_pool2d(p, self.grid)
        return p.flatten(2).transpose(1, 2)                        # (B, grid*grid, D)


class TinyEncoder(nn.Module):
    """Fixed random conv encoder for CPU tests (no download)."""

    def __init__(self, grid: int = 4, out_dim: int = 32, **_):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.register_buffer("w", torch.randn(out_dim, 3, 4, 4, generator=g) * 0.1)
        self.grid, self.out_dim = grid, out_dim

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.float() / 255.0 if images.dtype == torch.uint8 else images.float()
        f = F.conv2d(x, self.w, stride=4)
        f = F.adaptive_avg_pool2d(f, self.grid)
        return f.flatten(2).transpose(1, 2)


def build_encoder(cfg) -> nn.Module:
    kwargs = {k: v for k, v in dict(cfg).items() if k != "type"}
    return {"dino": DinoEncoder, "tiny": TinyEncoder}[cfg.type](**kwargs)
