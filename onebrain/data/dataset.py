"""Datasets that emit one unified sample format for every embodiment.

Sample dict (before collation):
  image        uint8 (3, S, S)        camera frame resized to a common size
  state        float (MAX_STATE_DIM)  raw proprio state, zero padded
  actions      float (H, MAX_ACTION_DIM) raw action chunk a_t..a_{t+H-1}, zero padded
  action_pad   bool  (H)              True where the chunk runs past the episode end
  eid          long  ()               embodiment id
  task         str                    language instruction

Normalization happens inside the policy (see onebrain.data.normalize) so checkpoints carry
their own stats.
"""
from __future__ import annotations

import random
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, Dataset, WeightedRandomSampler

from . import embodiments as E


def _import_lerobot():
    try:  # lerobot >= 0.3 layout
        from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    except ImportError:  # older layout
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    return LeRobotDataset, LeRobotDatasetMetadata


def resize_image(img: torch.Tensor, size: int) -> torch.Tensor:
    """(3,H,W) float in [0,1] or uint8 -> uint8 (3,size,size)."""
    if img.dtype == torch.uint8:
        img = img.float() / 255.0
    img = F.interpolate(img.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False)[0]
    return (img.clamp(0, 1) * 255).round().to(torch.uint8)


def split_episodes(n_episodes: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Deterministic episode-level split (never split frames of one episode across train/val)."""
    eps = list(range(n_episodes))
    random.Random(seed).shuffle(eps)
    n_val = max(1, int(round(n_episodes * val_fraction))) if val_fraction > 0 else 0
    return sorted(eps[n_val:]), sorted(eps[:n_val])


class LeRobotChunkDataset(Dataset):
    """Wraps a LeRobot hub dataset and returns action chunks of length `chunk_size`."""

    def __init__(
        self,
        embodiment: str,
        chunk_size: int,
        image_size: int,
        split: str = "train",
        val_fraction: float = 0.1,
        split_seed: int = 0,
        max_episodes: int | None = None,
        use_dataset_task: bool = False,
    ):
        LeRobotDataset, LeRobotDatasetMetadata = _import_lerobot()
        self.emb = E.get(embodiment)
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.use_dataset_task = use_dataset_task

        meta = LeRobotDatasetMetadata(self.emb.repo_id)
        n_eps = meta.total_episodes if max_episodes is None else min(max_episodes, meta.total_episodes)
        train_eps, val_eps = split_episodes(n_eps, val_fraction, split_seed)
        episodes = train_eps if split == "train" else val_eps

        fps = meta.fps
        # Load a contiguous episode range and select frames ourselves: some lerobot versions
        # mis-index non-contiguous `episodes=` subsets (which an episode split always produces).
        self.ds = LeRobotDataset(
            self.emb.repo_id,
            episodes=list(range(n_eps)) if n_eps < meta.total_episodes else None,
            delta_timestamps={"action": [i / fps for i in range(chunk_size)]},
        )
        ep_col = torch.as_tensor(self.ds.hf_dataset["episode_index"]).flatten()
        self.indices = torch.isin(ep_col, torch.tensor(episodes)).nonzero().squeeze(1).tolist()
        self.episodes = episodes
        st = meta.stats
        self.stats = {
            "a_min": torch.as_tensor(st["action"]["min"]).float(),
            "a_max": torch.as_tensor(st["action"]["max"]).float(),
            "s_min": torch.as_tensor(st[self.emb.state_key]["min"]).float(),
            "s_max": torch.as_tensor(st[self.emb.state_key]["max"]).float(),
        }

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict:
        s = self.ds[self.indices[idx]]
        task = s.get("task", self.emb.instruction) if self.use_dataset_task else self.emb.instruction
        return {
            "image": resize_image(s[self.emb.image_key], self.image_size),
            "state": E.pad_last(s[self.emb.state_key].float(), E.MAX_STATE_DIM),
            "actions": E.pad_last(s["action"].float(), E.MAX_ACTION_DIM),
            "action_pad": s["action_is_pad"].bool(),
            "eid": torch.tensor(self.emb.eid, dtype=torch.long),
            "task": task,
        }


class SyntheticChunkDataset(Dataset):
    """Learnable toy task for CPU smoke tests: the action chunk is a fixed function of the
    image colour and the state, different per embodiment. No downloads required."""

    def __init__(self, embodiment: str, chunk_size: int, image_size: int, n_samples: int = 512, seed: int = 0, **_):
        self.emb = E.get(embodiment)
        self.chunk_size, self.image_size, self.n = chunk_size, image_size, n_samples
        g = torch.Generator().manual_seed(seed + self.emb.eid)
        self.colors = torch.rand(n_samples, 3, generator=g)
        self.states = torch.rand(n_samples, self.emb.state_dim, generator=g) * 2 - 1
        self.W = torch.randn(3 + self.emb.state_dim, self.emb.action_dim, generator=g) * 0.5
        a_min = -torch.ones(self.emb.action_dim) * 3
        self.stats = {
            "a_min": a_min, "a_max": -a_min,
            "s_min": -torch.ones(self.emb.state_dim), "s_max": torch.ones(self.emb.state_dim),
        }

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict:
        c, s = self.colors[idx], self.states[idx]
        base = torch.cat([c, s]) @ self.W                     # (A,)
        ramp = torch.linspace(0, 1, self.chunk_size).unsqueeze(1)
        actions = base.unsqueeze(0) * (1 + ramp)              # chunk drifts over time
        image = (c.view(3, 1, 1).expand(3, self.image_size, self.image_size) * 255).to(torch.uint8)
        return {
            "image": image,
            "state": E.pad_last(s, E.MAX_STATE_DIM),
            "actions": E.pad_last(actions, E.MAX_ACTION_DIM),
            "action_pad": torch.zeros(self.chunk_size, dtype=torch.bool),
            "eid": torch.tensor(self.emb.eid, dtype=torch.long),
            "task": self.emb.instruction,
        }


def build_dataset(source: str, embodiment: str, **kwargs) -> Dataset:
    if source == "lerobot":
        return LeRobotChunkDataset(embodiment, **kwargs)
    if source == "synthetic":
        kwargs.pop("val_fraction", None)
        split = kwargs.pop("split", "train")
        kwargs.pop("split_seed", None)
        kwargs.pop("max_episodes", None)
        kwargs.pop("use_dataset_task", None)
        return SyntheticChunkDataset(embodiment, seed=0 if split == "train" else 10_000, **kwargs)
    raise ValueError(f"unknown data source {source!r}")


def build_mixture(
    datasets: Sequence[Dataset], weights: Sequence[float], num_samples: int, seed: int
) -> tuple[ConcatDataset, WeightedRandomSampler]:
    """Concatenate datasets and sample so that dataset i is drawn with probability weights[i],
    independent of its size. This is the knob for the data-mixture ablation."""
    concat = ConcatDataset(datasets)
    total_w = float(sum(weights))
    per_sample = []
    for ds, w in zip(datasets, weights):
        per_sample.extend([w / total_w / len(ds)] * len(ds))
    g = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(torch.tensor(per_sample, dtype=torch.double), num_samples, replacement=True, generator=g)
    return concat, sampler


def collate(batch: list[dict]) -> dict:
    out = {k: torch.stack([b[k] for b in batch]) for k in batch[0] if k != "task"}
    out["task"] = [b["task"] for b in batch]
    return out
