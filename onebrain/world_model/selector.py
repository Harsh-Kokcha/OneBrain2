"""World-model action selection (best-of-N with imagined rollouts).

1. The policy proposes N candidate action chunks (diverse, thanks to flow-matching sampling).
2. The world model imagines the latent state after executing the first `exec_steps` actions of
   each candidate.
3. Each imagined state is scored by its distance to the nearest "goal" latent (final frames of
   successful demos). The best candidate is executed.

Same idea as Monte-Carlo move selection in game AI: simulate the options, then pick.
"""
from __future__ import annotations

import torch

from .dynamics import LatentDynamics


class WorldModelSelector:
    def __init__(self, dynamics: LatentDynamics, encoder, goals: dict[int, torch.Tensor], exec_steps: int):
        self.dyn = dynamics.eval()
        self.enc = encoder.eval()
        self.goals = {e: dynamics.standardize(g.to(dynamics.z_mean.device)) for e, g in goals.items()}
        self.exec_steps = exec_steps

    @torch.no_grad()
    def costs(self, image: torch.Tensor, candidates: torch.Tensor, eid: int) -> torch.Tensor:
        """image: (3,S,S) uint8; candidates: (N,H,A) normalized+padded -> cost per candidate (N,)."""
        dev = self.dyn.z_mean.device
        z0 = self.dyn.standardize(self.enc(image.unsqueeze(0).to(dev)))          # (1,T,D)
        n = candidates.shape[0]
        chunk = candidates[:, : self.exec_steps].to(dev)
        if chunk.shape[1] < self.dyn.chunk:  # pad short chunks by holding the last action
            chunk = torch.cat([chunk, chunk[:, -1:].expand(-1, self.dyn.chunk - chunk.shape[1], -1)], 1)
        e = torch.full((n,), eid, dtype=torch.long, device=dev)
        z_pred = self.dyn(z0.expand(n, -1, -1), chunk[:, : self.dyn.chunk], e)  # (N,T,D)
        g = self.goals[eid]                                                       # (G,T,D)
        d = ((z_pred.unsqueeze(1) - g.unsqueeze(0)) ** 2).mean(dim=(2, 3))         # (N,G)
        return d.min(dim=1).values

    def select(self, image, candidates, eid) -> tuple[int, torch.Tensor]:
        c = self.costs(image, candidates, eid)
        return int(c.argmin()), c
