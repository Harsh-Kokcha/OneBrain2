"""Action-conditioned latent dynamics ("world action model").

Given latent tokens z_t of the current frame and an action chunk a_{t:t+H}, predict z_{t+H}.
Trained with a multi-step rollout loss: the model's own prediction is fed back in for K steps,
so it is evaluated the way the planner uses it (compounding error is penalised in training).
Latents are standardized with dataset statistics stored in the module.
"""
from __future__ import annotations

import torch
from torch import nn

from ..data import embodiments as E


class LatentDynamics(nn.Module):
    def __init__(self, latent_dim: int, n_tokens: int, chunk_size: int, d_model: int = 256, n_layers: int = 6,
                 n_heads: int = 8, dropout: float = 0.1, **_):
        super().__init__()
        self.latent_dim, self.n_tokens, self.chunk = latent_dim, n_tokens, chunk_size
        self.z_in = nn.Linear(latent_dim, d_model)
        self.a_in = nn.Linear(E.MAX_ACTION_DIM, d_model)
        self.emb = nn.Embedding(E.NUM_EMBODIMENTS, d_model)
        self.z_pos = nn.Parameter(torch.zeros(1, n_tokens, d_model))
        self.a_pos = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        nn.init.normal_(self.z_pos, std=0.02)
        nn.init.normal_(self.a_pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.net = nn.TransformerEncoder(layer, n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.z_out = nn.Linear(d_model, latent_dim)
        nn.init.zeros_(self.z_out.weight)   # start as the identity map (predict "no change")
        nn.init.zeros_(self.z_out.bias)
        self.register_buffer("z_mean", torch.zeros(latent_dim))
        self.register_buffer("z_std", torch.ones(latent_dim))

    def set_latent_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.z_mean.copy_(mean)
        self.z_std.copy_(std.clamp_min(1e-4))

    def standardize(self, z):
        return (z - self.z_mean) / self.z_std

    def forward(self, z: torch.Tensor, actions: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        """z: (B,N,D) standardized; actions: (B,H,A) normalized+padded -> z_next (B,N,D)."""
        tok = torch.cat([
            self.z_in(z) + self.z_pos,
            self.a_in(actions) + self.a_pos[:, : actions.shape[1]],
            self.emb(eid).unsqueeze(1),
        ], dim=1)
        h = self.norm(self.net(tok))[:, : self.n_tokens]
        return z + self.z_out(h)            # residual: predict the change

    def rollout(self, z0: torch.Tensor, action_chunks: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        """action_chunks: (B,K,H,A) -> predicted latents (B,K,N,D)."""
        preds, z = [], z0
        for k in range(action_chunks.shape[1]):
            z = self(z, action_chunks[:, k], eid)
            preds.append(z)
        return torch.stack(preds, 1)

    def rollout_loss(self, z0, action_chunks, targets, eid):
        pred = self.rollout(z0, action_chunks, eid)
        mse = ((pred - targets) ** 2).mean(dim=(0, 2, 3))           # per rollout step
        # Copy-last-frame baseline: a world model that does not beat this has learned nothing.
        copy = ((z0.unsqueeze(1) - targets) ** 2).mean(dim=(0, 2, 3))
        metrics = {f"wm/mse_step{k + 1}": v.detach() for k, v in enumerate(mse)}
        metrics.update({f"wm/copy_baseline_step{k + 1}": v.detach() for k, v in enumerate(copy)})
        return mse.mean(), metrics
