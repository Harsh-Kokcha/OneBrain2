"""OneBrainPolicy = backbone -> prefix tokens -> action head, with per-robot normalization."""
from __future__ import annotations

import torch
from omegaconf import DictConfig, OmegaConf
from torch import nn

from ..data import embodiments as E
from ..data.normalize import Normalizer
from .action_heads import HEADS
from .backbone import build_backbone
from .embodiment import EmbodimentAdapter


def _dim_masks(attr: str, max_dim: int) -> torch.Tensor:
    m = torch.zeros(E.NUM_EMBODIMENTS, max_dim, dtype=torch.bool)
    for e in E.EMBODIMENTS.values():
        m[e.eid, : getattr(e, attr)] = True
    return m


class OneBrainPolicy(nn.Module):
    def __init__(self, cfg: DictConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.backbone = build_backbone(cfg.backbone)
        self.prefix_proj = nn.Sequential(nn.Linear(self.backbone.out_dim, d), nn.LayerNorm(d))
        self.adapter = EmbodimentAdapter(cfg.embodiment_strategy, d)
        head_kwargs = OmegaConf.to_container(cfg.head, resolve=True)
        head_type = head_kwargs.pop("type")
        self.head = HEADS[head_type](self.adapter, d_model=d, chunk_size=cfg.chunk_size, **head_kwargs)
        self.normalizer = Normalizer()
        self.use_state = cfg.use_state
        self.register_buffer("a_dim_mask", _dim_masks("action_dim", E.MAX_ACTION_DIM), persistent=False)
        self.register_buffer("s_dim_mask", _dim_masks("state_dim", E.MAX_STATE_DIM), persistent=False)

    # ------------------------------------------------------------------------------------
    def encode(self, batch: dict):
        eid = batch["eid"]
        feats, valid = self.backbone(batch["image"], batch["task"])
        tokens, masks = [self.prefix_proj(feats)], [valid]
        if self.use_state:
            s = self.normalizer.norm_state(batch["state"], eid) * self.s_dim_mask[eid]
            tokens.append(self.adapter.state_token(s, eid))
            masks.append(torch.ones(eid.shape[0], 1, dtype=torch.bool, device=eid.device))
        extra = self.adapter.prefix_tokens(eid)
        if extra is not None:
            tokens.append(extra)
            masks.append(torch.ones(extra.shape[:2], dtype=torch.bool, device=eid.device))
        return torch.cat(tokens, 1), torch.cat(masks, 1)

    def compute_loss(self, batch: dict):
        eid = batch["eid"]
        dim_mask = self.a_dim_mask[eid]
        x1 = self.normalizer.norm_action(batch["actions"], eid) * dim_mask.unsqueeze(1)
        memory, valid = self.encode(batch)
        return self.head.loss(memory, valid, x1, eid, dim_mask, ~batch["action_pad"])

    @torch.no_grad()
    def predict(self, batch: dict, num_samples: int = 1, generator=None, **kw):
        """Returns (normalized, raw) action chunks, each (B, N, H, MAX_ACTION_DIM)."""
        eid = batch["eid"]
        memory, valid = self.encode(batch)
        x = self.head.sample(memory, valid, eid, self.a_dim_mask[eid], num_samples=num_samples, generator=generator, **kw)
        raw = self.normalizer.unnorm_action(x, eid) * self.a_dim_mask[eid][:, None, None, :]
        return x, raw

    # ------------------------------------------------------------------------------------
    def param_groups(self, lr: float, backbone_lr: float, weight_decay: float):
        bb = [p for p in self.backbone.parameters() if p.requires_grad]
        bb_ids = {id(p) for p in bb}
        rest = [p for p in self.parameters() if p.requires_grad and id(p) not in bb_ids]
        groups = [{"params": rest, "lr": lr, "weight_decay": weight_decay}]
        if bb:
            groups.append({"params": bb, "lr": backbone_lr, "weight_decay": weight_decay})
        return groups

    def num_params(self) -> dict:
        total = sum(p.numel() for p in self.parameters())
        train = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"params_total": total, "params_trainable": train}


def save_checkpoint(path, policy: OneBrainPolicy, step: int, extra: dict | None = None) -> None:
    # Frozen pretrained weights are re-downloaded at load time, so only trainable weights and
    # buffers (normalizer stats, LoRA adapters, heads) go into the file. Keeps LoRA ckpts small.
    frozen = {n for n, p in policy.named_parameters() if not p.requires_grad}
    state = {k: v for k, v in policy.state_dict().items() if k not in frozen}
    torch.save({"cfg": OmegaConf.to_container(policy.cfg, resolve=True), "state_dict": state, "step": step, **(extra or {})}, path)


def load_checkpoint(path, map_location="cpu") -> OneBrainPolicy:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    policy = OneBrainPolicy(OmegaConf.create(ckpt["cfg"]))
    missing, unexpected = policy.load_state_dict(ckpt["state_dict"], strict=False)
    frozen = {n for n, p in policy.named_parameters() if not p.requires_grad}
    bad_missing = [k for k in missing if k not in frozen]
    if bad_missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={bad_missing[:5]} unexpected={unexpected[:5]}")
    return policy
