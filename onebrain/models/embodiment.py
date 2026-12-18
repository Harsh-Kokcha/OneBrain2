"""How one network serves robots with different action dimensionality.

Three strategies, compared in the cross-embodiment ablation:

pad_mask           Shared linear in/out layers over the padded MAX_ACTION_DIM space. Padded dims
                   are zero on input and excluded from the loss. The model has to infer which
                   robot it is from the image + instruction alone.
embodiment_token   pad_mask + a learned embedding per robot, appended to the prefix and added to
                   every action token. Explicit, cheap identity signal.
per_embodiment_io  A separate input/output projection (and state projection) per robot, shared
                   transformer in between. No padding inside the network at all.
"""
from __future__ import annotations

import torch
from torch import nn

from ..data import embodiments as E

STRATEGIES = ("pad_mask", "embodiment_token", "per_embodiment_io")


class EmbodimentAdapter(nn.Module):
    def __init__(self, strategy: str, d_model: int):
        super().__init__()
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        self.strategy = strategy
        self.d = d_model
        A, S = E.MAX_ACTION_DIM, E.MAX_STATE_DIM
        if strategy == "per_embodiment_io":
            self.a_in = nn.ModuleDict({str(e.eid): nn.Linear(e.action_dim, d_model) for e in E.EMBODIMENTS.values()})
            self.a_out = nn.ModuleDict({str(e.eid): nn.Linear(d_model, e.action_dim) for e in E.EMBODIMENTS.values()})
            self.s_in = nn.ModuleDict({str(e.eid): nn.Linear(e.state_dim, d_model) for e in E.EMBODIMENTS.values()})
        else:
            self.a_in = nn.Linear(A, d_model)
            self.a_out = nn.Linear(d_model, A)
            self.s_in = nn.Linear(S, d_model)
        if strategy == "embodiment_token":
            self.emb = nn.Embedding(E.NUM_EMBODIMENTS, d_model)
            nn.init.normal_(self.emb.weight, std=0.02)

    # -- helpers ---------------------------------------------------------------------------
    def _per_emb(self, modules: nn.ModuleDict, x: torch.Tensor, eid: torch.Tensor, in_dim_fn, out_dim: int | None):
        """Apply a per-embodiment linear layer to a batch that may mix robots."""
        lead = x.shape[:-1]
        out_d = out_dim if out_dim is not None else self.d
        out = x.new_zeros(*lead, out_d)
        for e in eid.unique().tolist():
            sel = eid == e
            emb = E.by_id(e)
            xin = x[sel][..., : in_dim_fn(emb)] if in_dim_fn is not None else x[sel]
            y = modules[str(e)](xin)
            if out_dim is not None and y.shape[-1] < out_dim:
                y = E.pad_last(y, out_dim)
            out[sel] = y.to(out.dtype)
        return out

    # -- API -------------------------------------------------------------------------------
    def action_in(self, x: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        if self.strategy == "per_embodiment_io":
            return self._per_emb(self.a_in, x, eid, lambda e: e.action_dim, None)
        return self.a_in(x)

    def action_out(self, h: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        if self.strategy == "per_embodiment_io":
            return self._per_emb(self.a_out, h, eid, None, E.MAX_ACTION_DIM)
        return self.a_out(h)

    def state_token(self, s: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        if self.strategy == "per_embodiment_io":
            return self._per_emb(self.s_in, s, eid, lambda e: e.state_dim, None).unsqueeze(1)
        return self.s_in(s).unsqueeze(1)

    def prefix_tokens(self, eid: torch.Tensor) -> torch.Tensor | None:
        if self.strategy == "embodiment_token":
            return self.emb(eid).unsqueeze(1)
        return None

    def action_bias(self, eid: torch.Tensor) -> torch.Tensor | float:
        if self.strategy == "embodiment_token":
            return self.emb(eid).unsqueeze(1)
        return 0.0
