"""Statistics for reporting: seed-level confidence intervals and episode-level bootstrap.

Report both. Seed-level CIs capture training variance (what changes if you retrain);
the bootstrap captures evaluation noise from a finite number of episodes.
"""
from __future__ import annotations

import numpy as np

# two-sided 95% Student-t critical values, df = 1..30
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_ci(values) -> tuple[float, float]:
    """Mean and 95% half-width across seeds."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else float("nan"), float("nan")
    t = _T95[min(len(v) - 1, len(_T95)) - 1] if len(v) - 1 <= 30 else 1.96
    return float(v.mean()), float(t * v.std(ddof=1) / np.sqrt(len(v)))


def bootstrap_ci(successes, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile interval of a success rate from pooled episode outcomes."""
    x = np.asarray(successes, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_diff(a, b, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in success rate b - a when both were evaluated on the same episode seeds.
    Pairing removes the variance from 'some start states are just harder'."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, "paired test needs the same episodes"
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    d = (b[idx] - a[idx]).mean(1)
    return float((b - a).mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
