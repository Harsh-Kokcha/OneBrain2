"""Train a OneBrain policy (see configs/train_policy.yaml for every knob)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from onebrain.data.dataset import build_dataset, build_mixture, collate
from onebrain.data.embodiments import get as get_embodiment
from onebrain.models.policy import OneBrainPolicy, save_checkpoint
from onebrain.train_utils import EMA, infinite, random_shift, to_device, warmup_cosine
from onebrain.utils.logger import Logger
from onebrain.utils.repro import make_run_dir, save_run_metadata, seed_everything


def build_data(cfg: DictConfig, split: str):
    d = cfg.data
    common = dict(chunk_size=d.chunk_size, image_size=d.image_size, split=split, val_fraction=d.val_fraction,
                  split_seed=d.split_seed, max_episodes=d.max_episodes, use_dataset_task=d.use_dataset_task)
    return [build_dataset(d.source, e, **common) for e in d.embodiments]


@torch.no_grad()
def validate(policy, val_sets, cfg, device, amp_dtype) -> dict:
    """Per-embodiment validation loss with fixed noise so numbers are comparable across steps."""
    policy.eval()
    out = {}
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(12345)
        for name, ds in val_sets.items():
            loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False, collate_fn=collate, num_workers=0)
            losses = []
            for i, batch in enumerate(loader):
                if i >= cfg.train.val_batches:
                    break
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss, _ = policy.compute_loss(to_device(batch, device))
                losses.append(loss.item())
            if losses:
                out[f"val/loss_{name}"] = sum(losses) / len(losses)
    policy.train()
    return out


@hydra.main(config_path="../configs", config_name="train_policy", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed, cfg.deterministic)
    run_dir = make_run_dir(cfg.output_root, cfg.run_name, cfg.seed)
    save_run_metadata(run_dir, cfg, cfg.seed)
    print(OmegaConf.to_yaml(cfg))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (cfg.train.amp and device.type == "cuda") else None
    if amp_dtype is not None and not torch.cuda.is_bf16_supported():
        print("[train] GPU has no bf16 support (e.g. T4): training in fp32")
        amp_dtype = None

    # ---- data -----------------------------------------------------------------------------
    train_sets = build_data(cfg, "train")
    val_sets = {}
    if cfg.data.val_fraction > 0 or cfg.data.source == "synthetic":
        val_sets = dict(zip(cfg.data.embodiments, build_data(cfg, "val")))
    tc = cfg.train
    n_samples = tc.steps * tc.batch_size * tc.grad_accum
    concat, sampler = build_mixture(train_sets, list(cfg.data.weights), n_samples, cfg.seed)
    loader = DataLoader(concat, batch_size=tc.batch_size, sampler=sampler, collate_fn=collate, num_workers=tc.num_workers,
                        drop_last=True, pin_memory=device.type == "cuda", persistent_workers=tc.num_workers > 0)
    batches = infinite(loader)

    # ---- model ----------------------------------------------------------------------------
    policy = OneBrainPolicy(cfg.model)
    for e, ds in zip(cfg.data.embodiments, train_sets):
        policy.normalizer.set_stats(get_embodiment(e).eid, **ds.stats)
    policy.to(device).train()
    info = policy.num_params()
    print(f"[model] {info['params_trainable']:,} trainable / {info['params_total']:,} total params")

    opt = torch.optim.AdamW(policy.param_groups(tc.lr, tc.backbone_lr, tc.weight_decay), betas=(0.9, 0.95))
    sched = warmup_cosine(opt, tc.warmup_steps, tc.steps)
    ema = EMA(policy, tc.ema_decay) if tc.ema_decay > 0 else None
    logger = Logger(run_dir, cfg, cfg.wandb.enabled, cfg.wandb.project, name=f"{cfg.run_name}-s{cfg.seed}")
    logger.log(info, step=0)

    # ---- loop -----------------------------------------------------------------------------
    t0, last = time.time(), {}
    for step in range(1, tc.steps + 1):
        opt.zero_grad(set_to_none=True)
        for _ in range(tc.grad_accum):
            batch = next(batches)
            batch["image"] = random_shift(batch["image"], tc.augment_shift)
            batch = to_device(batch, device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, metrics = policy.compute_loss(batch)
            (loss / tc.grad_accum).backward()
        gnorm = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], tc.grad_clip)
        opt.step()
        sched.step()
        if ema is not None:
            ema.update(policy)

        if step % tc.log_every == 0 or step == 1:
            dt = time.time() - t0
            last = {"train/loss": loss.item(), "train/grad_norm": gnorm.item(), "train/lr": sched.get_last_lr()[0],
                    "perf/steps_per_sec": tc.log_every / dt if step > 1 else 0.0, **{k: v.item() for k, v in metrics.items()}}
            logger.log(last, step)
            print(f"step {step:6d}  loss {loss.item():.4f}  gnorm {gnorm.item():.2f}  lr {sched.get_last_lr()[0]:.2e}")
            t0 = time.time()

        if val_sets and (step % tc.val_every == 0 or step == tc.steps):
            if ema is not None:
                with ema.applied(policy):
                    v = validate(policy, val_sets, cfg, device, amp_dtype)
            else:
                v = validate(policy, val_sets, cfg, device, amp_dtype)
            logger.log(v, step)
            print("  " + "  ".join(f"{k} {val:.4f}" for k, val in v.items()))

        if step % tc.ckpt_every == 0 or step == tc.steps:
            name = "final.pt" if step == tc.steps else f"step{step}.pt"
            if ema is not None:
                with ema.applied(policy):
                    save_checkpoint(run_dir / name, policy, step)
            else:
                save_checkpoint(run_dir / name, policy, step)
            print(f"  saved {run_dir / name}")

    logger.finish()


if __name__ == "__main__":
    main()
