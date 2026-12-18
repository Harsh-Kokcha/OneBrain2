"""Save / load a trained world model together with everything the selector needs."""
from __future__ import annotations

import torch
from omegaconf import OmegaConf

from .dynamics import LatentDynamics
from .encoder import build_encoder


def save_world_model(path, dyn: LatentDynamics, model_cfg, encoder_cfg, goals: dict[int, torch.Tensor], step: int) -> None:
    torch.save({
        "model_cfg": OmegaConf.to_container(model_cfg, resolve=True),
        "encoder_cfg": OmegaConf.to_container(encoder_cfg, resolve=True),
        "latent_dim": dyn.latent_dim,
        "n_tokens": dyn.n_tokens,
        "chunk_size": dyn.chunk,
        "state_dict": dyn.state_dict(),
        "goals": {int(k): v.half() for k, v in goals.items()},
        "step": step,
    }, path)


def load_world_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model_cfg = {**ck["model_cfg"], "chunk_size": ck["chunk_size"]}
    dyn = LatentDynamics(ck["latent_dim"], ck["n_tokens"], **model_cfg)
    dyn.load_state_dict(ck["state_dict"])
    encoder = build_encoder(OmegaConf.create(ck["encoder_cfg"]))
    goals = {k: v.float() for k, v in ck["goals"].items()}
    return dyn.to(device).eval(), encoder.to(device).eval(), goals
