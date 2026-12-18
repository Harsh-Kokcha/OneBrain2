import sys
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture
def tiny_cfg():
    def make(strategy="embodiment_token", head="flow", chunk=8):
        cfg = OmegaConf.load(ROOT / "configs" / "model" / "tiny.yaml")
        cfg.embodiment_strategy = strategy
        cfg.head.type = head
        cfg.chunk_size = chunk
        return cfg

    return make


@pytest.fixture
def synth_batch():
    from onebrain.data.dataset import SyntheticChunkDataset, collate

    def make(chunk=8, n=8):
        a = SyntheticChunkDataset("synth_2d", chunk_size=chunk, image_size=32)
        b = SyntheticChunkDataset("synth_14d", chunk_size=chunk, image_size=32)
        items = [a[i] for i in range(n // 2)] + [b[i] for i in range(n // 2)]  # mixed robots in one batch
        return collate(items), (a, b)

    return make


def set_synth_stats(policy, datasets):
    for ds in datasets:
        policy.normalizer.set_stats(ds.emb.eid, **ds.stats)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
