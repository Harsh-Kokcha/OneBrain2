import pytest
import torch

from conftest import set_synth_stats
from onebrain.data import embodiments as E
from onebrain.models.embodiment import STRATEGIES
from onebrain.models.policy import OneBrainPolicy, load_checkpoint, save_checkpoint


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("head", ["flow", "discrete", "regression"])
def test_loss_and_predict_shapes(tiny_cfg, synth_batch, strategy, head):
    batch, dss = synth_batch()
    policy = OneBrainPolicy(tiny_cfg(strategy, head))
    set_synth_stats(policy, dss)
    loss, metrics = policy.compute_loss(batch)
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()
    norm, raw = policy.predict(batch, num_samples=3)
    assert norm.shape == (8, 3, 8, E.MAX_ACTION_DIM)
    # padded dims of the 2-D robot must come out exactly zero
    assert torch.all(raw[:4, :, :, 2:] == 0)


def test_padded_dims_do_not_affect_loss(tiny_cfg, synth_batch):
    """Garbage in padded action dims must not change the loss (the mask must work)."""
    batch, dss = synth_batch()
    policy = OneBrainPolicy(tiny_cfg("pad_mask", "regression")).eval()
    set_synth_stats(policy, dss)
    l1, _ = policy.compute_loss(batch)
    batch2 = dict(batch)
    a = batch["actions"].clone()
    a[:4, :, 2:] = 1e3      # synth_2d samples: dims 2.. are padding
    batch2["actions"] = a
    l2, _ = policy.compute_loss(batch2)
    assert torch.allclose(l1, l2)


def test_padded_chunk_steps_do_not_affect_loss(tiny_cfg, synth_batch):
    batch, dss = synth_batch()
    policy = OneBrainPolicy(tiny_cfg("embodiment_token", "regression")).eval()
    set_synth_stats(policy, dss)
    batch["action_pad"][:, -2:] = True
    l1, _ = policy.compute_loss(batch)
    batch["actions"] = batch["actions"].clone()
    batch["actions"][:, -2:] = 1e3
    l2, _ = policy.compute_loss(batch)
    assert torch.allclose(l1, l2)


def test_each_sample_weighs_equally_regardless_of_action_dim():
    """A 2-D robot's sample must count as much as a 14-D robot's in the batch loss."""
    from onebrain.models.action_heads import _masked_mean

    err = torch.zeros(2, 4, 14)
    err[0, :, :2] = 1.0          # 2-D robot: error 1 on its 2 real dims
    dim_mask = torch.zeros(2, 14, dtype=torch.bool)
    dim_mask[0, :2] = True
    dim_mask[1, :] = True        # 14-D robot: zero error
    loss = _masked_mean(err, dim_mask, torch.ones(2, 4, dtype=torch.bool))
    assert torch.isclose(loss, torch.tensor(0.5)), "element-weighted mean would give 1/8"


def test_overfits_tiny_batch(tiny_cfg, synth_batch):
    """Sanity check every training stack should pass: the loss must fall on a fixed batch."""
    batch, dss = synth_batch()
    policy = OneBrainPolicy(tiny_cfg("per_embodiment_io", "regression"))
    set_synth_stats(policy, dss)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss, _ = policy.compute_loss(batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.3 * first


def test_checkpoint_roundtrip(tmp_path, tiny_cfg, synth_batch):
    batch, dss = synth_batch()
    policy = OneBrainPolicy(tiny_cfg()).eval()
    set_synth_stats(policy, dss)
    save_checkpoint(tmp_path / "p.pt", policy, step=1)
    loaded = load_checkpoint(tmp_path / "p.pt").eval()
    g1, g2 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    _, r1 = policy.predict(batch, generator=g1)
    _, r2 = loaded.predict(batch, generator=g2)
    assert torch.allclose(r1, r2, atol=1e-6)
    assert torch.equal(loaded.normalizer.a_max, policy.normalizer.a_max)


def test_flow_samples_are_diverse_regression_are_not(tiny_cfg, synth_batch):
    batch, dss = synth_batch()
    flow = OneBrainPolicy(tiny_cfg(head="flow")).eval()
    reg = OneBrainPolicy(tiny_cfg(head="regression")).eval()
    for p in (flow, reg):
        set_synth_stats(p, dss)
    nf, _ = flow.predict(batch, num_samples=4)
    nr, _ = reg.predict(batch, num_samples=4)
    assert nf.std(dim=1).mean() > 1e-3
    assert nr.std(dim=1).max() == 0
