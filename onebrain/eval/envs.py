"""Simulation environments and conversion from env observations to policy batches."""
from __future__ import annotations

import importlib

import numpy as np
import torch

from ..data import embodiments as E
from ..data.dataset import resize_image


class SyntheticEnv:
    """Gym-like toy env matching SyntheticChunkDataset, for testing the eval loop on CPU.
    Success = the executed action is close to the expert action for this observation."""

    def __init__(self, embodiment: str, image_size: int = 32, horizon: int = 20, tol: float = 0.5, seed: int = 0):
        from ..data.dataset import SyntheticChunkDataset

        self.emb = E.get(embodiment)
        self.ref = SyntheticChunkDataset(embodiment, chunk_size=1, image_size=image_size, seed=seed)
        self.horizon, self.tol = horizon, tol
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.t, self.err = 0, []
        return self._obs(), {}

    def _obs(self):
        self.idx = int(self.rng.integers(len(self.ref)))
        s = self.ref[self.idx]
        return {"pixels": s["image"].permute(1, 2, 0).numpy(), "agent_pos": s["state"][: self.emb.state_dim].numpy()}

    def step(self, action):
        target = self.ref[self.idx]["actions"][0, : self.emb.action_dim].numpy()
        self.err.append(float(np.abs(np.asarray(action) - target).mean()))
        self.t += 1
        done = self.t >= self.horizon
        success = done and float(np.mean(self.err)) < self.tol
        return self._obs(), -self.err[-1], done, False, {"is_success": success}

    def close(self):
        pass


def make_env(embodiment: str, **kw):
    emb = E.get(embodiment)
    if emb.name.startswith("synth"):
        return SyntheticEnv(embodiment, **kw)
    import gymnasium as gym

    importlib.import_module(emb.env_package)   # registers the env ids
    return gym.make(emb.env_id, max_episode_steps=emb.max_episode_steps, **emb.env_kwargs)


def obs_to_batch(obs: dict, embodiment: str, image_size: int, device) -> dict:
    emb = E.get(embodiment)
    pix = obs["pixels"]
    if isinstance(pix, dict):   # multi-camera envs (ALOHA): pick the camera the model was trained on
        cam = emb.image_key.split(".")[-1]
        pix = pix[cam]
    img = torch.as_tensor(np.ascontiguousarray(pix)).permute(2, 0, 1)
    state = torch.as_tensor(np.asarray(obs["agent_pos"]), dtype=torch.float32)
    return {
        "image": resize_image(img, image_size).unsqueeze(0).to(device),
        "state": E.pad_last(state, E.MAX_STATE_DIM).unsqueeze(0).to(device),
        "eid": torch.tensor([emb.eid], device=device),
        "task": [emb.instruction],
    }
