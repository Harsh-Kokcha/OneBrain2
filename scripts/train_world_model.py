"""Train the action-conditioned latent world model (see configs/train_wm.yaml)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import ConcatDataset, DataLoader

from onebrain.data.dataset import split_episodes
from onebrain.train_utils import infinite, warmup_cosine
from onebrain.utils.logger import Logger
from onebrain.utils.repro import make_run_dir, save_run_metadata, seed_everything
from onebrain.world_model.dynamics import LatentDynamics
from onebrain.world_model.io import save_world_model
from onebrain.world_model.latent_data import LatentRolloutDataset, goal_latents, latent_stats


@torch.no_grad()
def evaluate(dyn, loader, device, max_batches=50) -> dict:
    dyn.eval()
    sums, n = {}, 0
    for i, b in enumerate(loader):
        if i >= max_batches:
            break
        z0, tg = dyn.standardize(b["z0"].to(device)), dyn.standardize(b["targets"].to(device))
        _, m = dyn.rollout_loss(z0, b["actions"].to(device), tg, b["eid"].to(device))
        for k, v in m.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        n += 1
    dyn.train()
    out = {f"val/{k}": v / max(n, 1) for k, v in sums.items()}
    # headline number: how much better than "nothing changes" at the last rollout step
    K = sum(1 for k in out if "mse_step" in k)
    if K:
        out["val/wm/gain_over_copy_lastStep"] = 1 - out[f"val/wm/mse_step{K}"] / max(out[f"val/wm/copy_baseline_step{K}"], 1e-8)
    return out


@hydra.main(config_path="../configs", config_name="train_wm", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed)
    run_dir = make_run_dir(cfg.output_root, cfg.run_name, cfg.seed)
    save_run_metadata(run_dir, cfg, cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    caches = [torch.load(p, map_location="cpu", weights_only=False) for p in cfg.caches]
    enc_cfgs = {json.dumps(c["encoder_cfg"], sort_keys=True) for c in caches}
    assert len(enc_cfgs) == 1, f"all caches must come from the same encoder, got {enc_cfgs}"

    mc = cfg.model
    train_sets, val_sets, goals, train_caches = [], [], {}, []
    for c in caches:
        n_eps = int(c["episode"].max()) + 1
        tr, va = split_episodes(n_eps, cfg.val_fraction, cfg.split_seed)
        train_sets.append(LatentRolloutDataset(c, mc.chunk_size, mc.horizon, tr))
        if va:
            val_sets.append(LatentRolloutDataset(c, mc.chunk_size, mc.horizon, va))
        goals[int(c["eid"])] = goal_latents(c, tr)
        train_caches.append(c)

    n_tokens, latent_dim = caches[0]["latents"].shape[1:]
    dyn = LatentDynamics(latent_dim, n_tokens, **OmegaConf.to_container(mc, resolve=True))
    dyn.set_latent_stats(*latent_stats(train_caches))
    dyn.to(device).train()

    tc = cfg.train
    loader = DataLoader(ConcatDataset(train_sets), batch_size=tc.batch_size, shuffle=True, drop_last=True, num_workers=tc.num_workers)
    val_loader = DataLoader(ConcatDataset(val_sets), batch_size=tc.batch_size, shuffle=False) if val_sets else None
    batches = infinite(loader)
    opt = torch.optim.AdamW(dyn.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    sched = warmup_cosine(opt, tc.warmup_steps, tc.steps)
    logger = Logger(run_dir, cfg, cfg.wandb.enabled, cfg.wandb.project, name=f"{cfg.run_name}-s{cfg.seed}")

    for step in range(1, tc.steps + 1):
        b = next(batches)
        z0, tg = dyn.standardize(b["z0"].to(device)), dyn.standardize(b["targets"].to(device))
        loss, m = dyn.rollout_loss(z0, b["actions"].to(device), tg, b["eid"].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dyn.parameters(), tc.grad_clip)
        opt.step()
        sched.step()
        if step % tc.log_every == 0 or step == 1:
            logger.log({"train/loss": loss.item(), **{f"train/{k}": v.item() for k, v in m.items()}}, step)
            print(f"step {step:6d}  loss {loss.item():.5f}")
        if val_loader is not None and (step % tc.val_every == 0 or step == tc.steps):
            v = evaluate(dyn, val_loader, device)
            logger.log(v, step)
            print("  " + "  ".join(f"{k} {x:.4f}" for k, x in v.items() if "step" not in k or "gain" in k))

    save_world_model(run_dir / "world_model.pt", dyn, mc, OmegaConf.create(caches[0]["encoder_cfg"]), goals, tc.steps)
    print(f"saved {run_dir / 'world_model.pt'}")
    logger.finish()


if __name__ == "__main__":
    main()
