import numpy as np
import torch

from onebrain.eval.stats import bootstrap_ci, paired_bootstrap_diff, t_ci
from onebrain.models.policy import OneBrainPolicy
from onebrain.utils.repro import seed_everything


def test_t_ci_matches_hand_computation():
    m, hw = t_ci([0.6, 0.7, 0.8])
    assert abs(m - 0.7) < 1e-9
    assert abs(hw - 4.303 * 0.1 / np.sqrt(3)) < 1e-6


def test_bootstrap_contains_mean():
    x = [1] * 30 + [0] * 20
    m, lo, hi = bootstrap_ci(x)
    assert lo < m < hi and abs(m - 0.6) < 1e-9


def test_paired_diff_detects_clear_improvement():
    a = [0] * 50
    b = [1] * 40 + [0] * 10
    d, lo, hi = paired_bootstrap_diff(a, b)
    assert abs(d - 0.8) < 1e-9 and lo > 0


def test_same_seed_same_loss(tiny_cfg, synth_batch):
    from conftest import set_synth_stats

    losses = []
    for _ in range(2):
        seed_everything(7)
        batch, dss = synth_batch()
        p = OneBrainPolicy(tiny_cfg())
        set_synth_stats(p, dss)
        losses.append(p.compute_loss(batch)[0].item())
    assert losses[0] == losses[1]
