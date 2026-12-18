"""Per-embodiment min-max normalization to [-1, 1].

Stats live in a module (as buffers) so they are saved inside every checkpoint: an evaluated
checkpoint can never silently use different normalization than it was trained with.
"""
from __future__ import annotations

import torch
from torch import nn

from .embodiments import MAX_ACTION_DIM, MAX_STATE_DIM, NUM_EMBODIMENTS

EPS = 1e-6


class Normalizer(nn.Module):
    def __init__(self):
        super().__init__()
        # Padded dims get min=-1, max=1 so they are the identity map.
        self.register_buffer("a_min", -torch.ones(NUM_EMBODIMENTS, MAX_ACTION_DIM))
        self.register_buffer("a_max", torch.ones(NUM_EMBODIMENTS, MAX_ACTION_DIM))
        self.register_buffer("s_min", -torch.ones(NUM_EMBODIMENTS, MAX_STATE_DIM))
        self.register_buffer("s_max", torch.ones(NUM_EMBODIMENTS, MAX_STATE_DIM))

    def set_stats(self, eid: int, a_min, a_max, s_min, s_max) -> None:
        a_min, a_max = torch.as_tensor(a_min).float().flatten(), torch.as_tensor(a_max).float().flatten()
        s_min, s_max = torch.as_tensor(s_min).float().flatten(), torch.as_tensor(s_max).float().flatten()
        self.a_min[eid, : a_min.numel()] = a_min
        self.a_max[eid, : a_max.numel()] = a_max
        self.s_min[eid, : s_min.numel()] = s_min
        self.s_max[eid, : s_max.numel()] = s_max

    @staticmethod
    def _norm(x, lo, hi):
        return 2.0 * (x - lo) / (hi - lo + EPS) - 1.0

    @staticmethod
    def _unnorm(x, lo, hi):
        return (x + 1.0) / 2.0 * (hi - lo + EPS) + lo

    def _expand(self, buf, eid, x):
        stats = buf[eid]  # (B, D)
        while stats.dim() < x.dim():
            stats = stats.unsqueeze(-2)
        return stats

    def norm_action(self, a, eid):
        return self._norm(a, self._expand(self.a_min, eid, a), self._expand(self.a_max, eid, a))

    def unnorm_action(self, a, eid):
        return self._unnorm(a, self._expand(self.a_min, eid, a), self._expand(self.a_max, eid, a))

    def norm_state(self, s, eid):
        return self._norm(s, self._expand(self.s_min, eid, s), self._expand(self.s_max, eid, s))
