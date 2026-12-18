"""Cached latents for world-model training.

Encoding every frame with DINOv2 once (scripts/cache_latents.py) makes world-model training
~100x cheaper than re-encoding images each step, and makes runs exactly repeatable.

Cache file (torch.save dict):
  latents  (F, N, D) float16   frame latents, episodes contiguous and in time order
  actions  (F, A)    float32   raw actions
  episode  (F,)      long
  eid      int
  a_min, a_max (A,)            action normalization stats (same as the policy uses)
"""
from __future__ import annotations

import torch
from torch.utils.data import Dataset

from ..data import embodiments as E


def normalize_actions(a: torch.Tensor, a_min: torch.Tensor, a_max: torch.Tensor) -> torch.Tensor:
    return 2.0 * (a - a_min) / (a_max - a_min + 1e-6) - 1.0


class LatentRolloutDataset(Dataset):
    """Samples (z_t, K action chunks of length H, z_{t+H}, ..., z_{t+KH}) inside one episode."""

    def __init__(self, cache: dict, chunk_size: int, horizon: int, episodes: list[int] | None = None):
        self.z = cache["latents"]
        self.eid = int(cache["eid"])
        a = normalize_actions(cache["actions"].float(), cache["a_min"].float(), cache["a_max"].float())
        self.a = E.pad_last(a, E.MAX_ACTION_DIM)
        self.H, self.K = chunk_size, horizon
        ep = cache["episode"]
        span = chunk_size * horizon
        # index t is valid if frame t+span exists and belongs to the same episode
        n = ep.shape[0]
        valid = torch.zeros(n, dtype=torch.bool)
        valid[: n - span] = ep[: n - span] == ep[span:]
        if episodes is not None:
            valid &= torch.isin(ep, torch.tensor(episodes))
        self.starts = valid.nonzero().squeeze(1)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, i: int) -> dict:
        t = int(self.starts[i])
        H, K = self.H, self.K
        return {
            "z0": self.z[t].float(),
            "actions": self.a[t: t + H * K].view(K, H, -1),
            "targets": self.z[t + H: t + H * K + 1: H].float(),
            "eid": torch.tensor(self.eid),
        }


def latent_stats(caches: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    z = torch.cat([c["latents"].float().flatten(0, 1) for c in caches])
    return z.mean(0), z.std(0)


def goal_latents(cache: dict, episodes: list[int] | None = None, last_k: int = 1) -> torch.Tensor:
    """Final frame(s) of each demo episode = examples of 'task solved'. (G, N, D)."""
    ep = cache["episode"]
    is_last = torch.ones_like(ep, dtype=torch.bool)
    is_last[:-1] = ep[:-1] != ep[1:]
    idx = is_last.nonzero().squeeze(1)
    if episodes is not None:
        idx = idx[torch.isin(ep[idx], torch.tensor(episodes))]
    if last_k > 1:
        idx = torch.cat([idx - k for k in range(last_k)])
    return cache["latents"][idx].float()


def synthetic_cache(eid: int, action_dim: int, n_episodes: int = 20, ep_len: int = 60, n_tokens: int = 16,
                    latent_dim: int = 32, seed: int = 0) -> dict:
    """Toy latent dynamics z_{t+1} = z_t + B a_t (+ noise), for tests."""
    g = torch.Generator().manual_seed(seed + eid)
    B = torch.randn(action_dim, n_tokens * latent_dim, generator=g) * 0.05
    lat, act, eps = [], [], []
    for e in range(n_episodes):
        z = torch.randn(n_tokens * latent_dim, generator=g)
        for _ in range(ep_len):
            a = torch.rand(action_dim, generator=g) * 2 - 1
            lat.append(z.clone())
            act.append(a)
            eps.append(e)
            z = z + a @ B + 0.01 * torch.randn(z.shape, generator=g)
    return {
        "latents": torch.stack(lat).view(-1, n_tokens, latent_dim).half(),
        "actions": torch.stack(act),
        "episode": torch.tensor(eps),
        "eid": eid,
        "a_min": -torch.ones(action_dim),
        "a_max": torch.ones(action_dim),
    }
