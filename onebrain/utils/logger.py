"""Metric logger: always writes metrics.jsonl in the run dir; mirrors to W&B when enabled."""
from __future__ import annotations

import json
from pathlib import Path


class Logger:
    def __init__(self, run_dir: Path, cfg=None, use_wandb: bool = False, project: str = "onebrain", name: str | None = None):
        self.path = Path(run_dir) / "metrics.jsonl"
        self.wandb = None
        if use_wandb:
            try:
                import wandb
                from omegaconf import OmegaConf

                self.wandb = wandb.init(
                    project=project,
                    name=name,
                    config=OmegaConf.to_container(cfg, resolve=True) if cfg is not None else None,
                    dir=str(run_dir),
                )
            except ImportError:
                print("[logger] wandb not installed; logging to metrics.jsonl only")

    def log(self, metrics: dict, step: int) -> None:
        record = {"step": step, **{k: float(v) for k, v in metrics.items()}}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
        if self.wandb is not None:
            self.wandb.log(metrics, step=step)

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()
