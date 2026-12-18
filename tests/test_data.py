import torch

from onebrain.data import embodiments as E
from onebrain.data.dataset import SyntheticChunkDataset, build_mixture, collate, split_episodes
from onebrain.data.normalize import Normalizer


def test_episode_split_is_deterministic_and_disjoint():
    tr1, va1 = split_episodes(100, 0.1, seed=0)
    tr2, va2 = split_episodes(100, 0.1, seed=0)
    assert (tr1, va1) == (tr2, va2)
    assert not set(tr1) & set(va1)
    assert len(va1) == 10 and len(tr1) + len(va1) == 100


def test_sample_format_is_padded():
    ds = SyntheticChunkDataset("synth_2d", chunk_size=8, image_size=32)
    s = ds[0]
    assert s["image"].dtype == torch.uint8 and s["image"].shape == (3, 32, 32)
    assert s["actions"].shape == (8, E.MAX_ACTION_DIM)
    assert torch.all(s["actions"][:, 2:] == 0), "padded action dims must be zero"
    assert s["state"].shape == (E.MAX_STATE_DIM,)


def test_normalizer_roundtrip_per_embodiment():
    n = Normalizer()
    n.set_stats(0, a_min=[-2, 0], a_max=[2, 10], s_min=[0, 0], s_max=[1, 1])
    n.set_stats(1, a_min=-torch.ones(14) * 5, a_max=torch.ones(14) * 5, s_min=-torch.ones(14), s_max=torch.ones(14))
    a = torch.randn(4, 8, E.MAX_ACTION_DIM)
    eid = torch.tensor([0, 1, 0, 1])
    back = n.unnorm_action(n.norm_action(a, eid), eid)
    assert torch.allclose(a, back, atol=1e-4)
    x = n.norm_action(torch.tensor([[[2.0, 10.0] + [0.0] * 12]]), torch.tensor([0]))
    assert torch.allclose(x[0, 0, :2], torch.ones(2), atol=1e-4)


def test_mixture_respects_weights_not_sizes():
    big = SyntheticChunkDataset("synth_2d", 4, 8, n_samples=900)
    small = SyntheticChunkDataset("synth_14d", 4, 8, n_samples=100)
    concat, sampler = build_mixture([big, small], [0.5, 0.5], num_samples=4000, seed=0)
    idx = torch.tensor(list(iter(sampler)))
    frac_small = (idx >= len(big)).float().mean().item()
    assert 0.45 < frac_small < 0.55


def test_collate_keeps_tasks_as_list():
    ds = SyntheticChunkDataset("synth_2d", 4, 8)
    b = collate([ds[0], ds[1]])
    assert b["task"] == [ds.emb.instruction] * 2 and b["actions"].shape[0] == 2
