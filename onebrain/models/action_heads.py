"""Action heads, all written from scratch on top of a shared transformer decoder.

Every head cross-attends to the prefix (VLM features + state token [+ embodiment token]) and
predicts a chunk of H future actions in the padded, normalized action space.

flow       Flow matching (rectified flow), as in pi0 / SmolVLA. Learns a velocity field from
           Gaussian noise to the action chunk; sampled with a few Euler steps. Multimodal, and
           gives diverse candidates for world-model action selection.
discrete   RT-2 / OpenVLA style: each action dim is quantized into `n_bins` bins and predicted
           with cross-entropy. Candidates are drawn by sampling the per-bin softmax.
regression ACT style deterministic L1 regression. Unimodal: N candidates are identical, which is
           exactly why it is a useful baseline for the action-selection ablation.

Shared loss conventions:
  x1        (B,H,A) normalized target chunk (padded dims are 0)
  dim_mask  (B,A)   True for real action dims of each sample's robot
  step_mask (B,H)   True for chunk steps inside the episode
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .embodiment import EmbodimentAdapter


class ActionTransformer(nn.Module):
    def __init__(self, d_model: int, n_layers: int, n_heads: int, chunk_size: int, dropout: float = 0.1):
        super().__init__()
        layer = nn.TransformerDecoderLayer(
            d_model, n_heads, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.decoder = nn.TransformerDecoder(layer, n_layers)
        self.pos = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens, memory, memory_valid):
        h = tokens + self.pos[:, : tokens.shape[1]]
        h = self.decoder(h, memory, memory_key_padding_mask=~memory_valid)
        return self.norm(h)


def _masked_mean(err: torch.Tensor, dim_mask: torch.Tensor, step_mask: torch.Tensor) -> torch.Tensor:
    """Mean over each sample's valid (step, dim) entries, THEN over the batch.

    Averaging over all valid entries at once would weight a 14-D robot's sample 7x more than
    a 2-D robot's, starving the low-dimensional robot of gradient in mixed batches.
    """
    m = (step_mask.unsqueeze(-1) & dim_mask.unsqueeze(1)).to(err.dtype)  # (B,H,A)
    per_sample = (err * m).sum(dim=(1, 2)) / m.sum(dim=(1, 2)).clamp_min(1.0)
    return per_sample.mean()


def _repeat(x, n):
    return x.repeat_interleave(n, dim=0)


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    ang = t[:, None] * 1000.0 * freqs[None]
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


class FlowMatchingHead(nn.Module):
    def __init__(self, adapter: EmbodimentAdapter, d_model: int, n_layers: int, n_heads: int, chunk_size: int,
                 dropout: float = 0.1, num_steps: int = 10, time_sampling: str = "beta", **_):
        super().__init__()
        self.adapter, self.chunk, self.num_steps, self.time_sampling = adapter, chunk_size, num_steps, time_sampling
        self.net = ActionTransformer(d_model, n_layers, n_heads, chunk_size, dropout)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.d = d_model

    def _sample_t(self, b, device):
        if self.time_sampling == "uniform":
            return torch.rand(b, device=device)
        # pi0-style: emphasise the noisy end (small t), where the velocity is hardest to predict.
        beta = torch.distributions.Beta(torch.tensor(1.5, device=device), torch.tensor(1.0, device=device))
        return (1.0 - beta.sample((b,))) * 0.999 + 0.001

    def velocity(self, xt, t, memory, memory_valid, eid):
        h = self.adapter.action_in(xt, eid) + self.time_mlp(sinusoidal(t, self.d)).unsqueeze(1) + self.adapter.action_bias(eid)
        return self.adapter.action_out(self.net(h, memory, memory_valid), eid)

    def loss(self, memory, memory_valid, x1, eid, dim_mask, step_mask):
        b = x1.shape[0]
        x0 = torch.randn_like(x1) * dim_mask.unsqueeze(1)
        t = self._sample_t(b, x1.device)
        xt = (1 - t)[:, None, None] * x0 + t[:, None, None] * x1
        v = self.velocity(xt, t, memory, memory_valid, eid)
        loss = _masked_mean((v - (x1 - x0)) ** 2, dim_mask, step_mask)
        return loss, {"loss/flow_mse": loss.detach()}

    @torch.no_grad()
    def sample(self, memory, memory_valid, eid, dim_mask, num_samples: int = 1, num_steps: int | None = None, generator=None):
        k = num_steps or self.num_steps
        b = memory.shape[0]
        mem, val, e, dm = (_repeat(memory, num_samples), _repeat(memory_valid, num_samples),
                           _repeat(eid, num_samples), _repeat(dim_mask, num_samples))
        shape = (b * num_samples, self.chunk, dm.shape[-1])
        x = torch.randn(shape, device=memory.device, generator=generator) * dm.unsqueeze(1)
        for i in range(k):
            t = torch.full((x.shape[0],), i / k, device=x.device)
            x = x + self.velocity(x, t, mem, val, e) / k
        x = x * dm.unsqueeze(1)
        return x.view(b, num_samples, self.chunk, -1)


class DiscreteHead(nn.Module):
    def __init__(self, adapter: EmbodimentAdapter, d_model: int, n_layers: int, n_heads: int, chunk_size: int,
                 dropout: float = 0.1, n_bins: int = 256, temperature: float = 1.0, **_):
        super().__init__()
        from ..data.embodiments import MAX_ACTION_DIM

        self.adapter, self.chunk, self.n_bins, self.A, self.temperature = adapter, chunk_size, n_bins, MAX_ACTION_DIM, temperature
        self.net = ActionTransformer(d_model, n_layers, n_heads, chunk_size, dropout)
        self.queries = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        nn.init.normal_(self.queries, std=0.02)
        self.out = nn.Linear(d_model, MAX_ACTION_DIM * n_bins)
        self.register_buffer("centers", torch.linspace(-1, 1, n_bins))

    def _logits(self, memory, memory_valid, eid):
        q = self.queries.expand(memory.shape[0], -1, -1) + self.adapter.action_bias(eid)
        h = self.net(q, memory, memory_valid)
        return self.out(h).view(h.shape[0], self.chunk, self.A, self.n_bins)

    def to_bins(self, x):
        return ((x.clamp(-1, 1) + 1) / 2 * (self.n_bins - 1)).round().long()

    def loss(self, memory, memory_valid, x1, eid, dim_mask, step_mask):
        logits = self._logits(memory, memory_valid, eid)
        ce = F.cross_entropy(logits.flatten(0, 2), self.to_bins(x1).flatten(), reduction="none").view_as(x1)
        loss = _masked_mean(ce, dim_mask, step_mask)
        return loss, {"loss/ce": loss.detach()}

    @torch.no_grad()
    def sample(self, memory, memory_valid, eid, dim_mask, num_samples: int = 1, generator=None, **_):
        logits = self._logits(memory, memory_valid, eid)  # (B,H,A,K)
        b = logits.shape[0]
        if num_samples == 1:
            idx = logits.argmax(-1).unsqueeze(1)
        else:
            probs = F.softmax(logits / self.temperature, dim=-1).flatten(0, 2)
            idx = torch.multinomial(probs, num_samples, replacement=True, generator=generator)
            idx = idx.view(b, self.chunk, self.A, num_samples).permute(0, 3, 1, 2)
        x = self.centers[idx]
        return x * dim_mask[:, None, None, :]


class RegressionHead(nn.Module):
    def __init__(self, adapter: EmbodimentAdapter, d_model: int, n_layers: int, n_heads: int, chunk_size: int,
                 dropout: float = 0.1, **_):
        super().__init__()
        self.adapter, self.chunk = adapter, chunk_size
        self.net = ActionTransformer(d_model, n_layers, n_heads, chunk_size, dropout)
        self.queries = nn.Parameter(torch.zeros(1, chunk_size, d_model))
        nn.init.normal_(self.queries, std=0.02)

    def _predict(self, memory, memory_valid, eid):
        q = self.queries.expand(memory.shape[0], -1, -1) + self.adapter.action_bias(eid)
        return self.adapter.action_out(self.net(q, memory, memory_valid), eid)

    def loss(self, memory, memory_valid, x1, eid, dim_mask, step_mask):
        loss = _masked_mean((self._predict(memory, memory_valid, eid) - x1).abs(), dim_mask, step_mask)
        return loss, {"loss/l1": loss.detach()}

    @torch.no_grad()
    def sample(self, memory, memory_valid, eid, dim_mask, num_samples: int = 1, **_):
        x = self._predict(memory, memory_valid, eid) * dim_mask.unsqueeze(1)
        return x.unsqueeze(1).expand(-1, num_samples, -1, -1)


HEADS = {"flow": FlowMatchingHead, "discrete": DiscreteHead, "regression": RegressionHead}
