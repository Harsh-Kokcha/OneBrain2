"""Reproducibility helpers: seeding, git provenance, run directories.

Every run directory gets:
  config.yaml      fully resolved config
  provenance.json  git commit, dirty flag, seed, command line, library versions
so any number in the report can be traced back to the exact code + config that made it.
"""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _git(args: list[str]) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def git_info() -> dict:
    status = _git(["status", "--porcelain"])
    return {
        "commit": _git(["rev-parse", "HEAD"]),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(status) if status is not None else None,
    }


def provenance(seed: int) -> dict:
    versions = {"python": sys.version.split()[0], "torch": torch.__version__}
    for mod in ("transformers", "peft", "lerobot", "numpy"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001 - optional deps
            versions[mod] = None
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "seed": seed,
        "argv": sys.argv,
        "git": git_info(),
        "platform": platform.platform(),
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "versions": versions,
    }


def make_run_dir(root: str | Path, name: str, seed: int) -> Path:
    run_dir = Path(root) / name / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_run_metadata(run_dir: Path, cfg, seed: int) -> None:
    from omegaconf import OmegaConf

    OmegaConf.save(cfg, run_dir / "config.yaml", resolve=True)
    with open(run_dir / "provenance.json", "w") as f:
        json.dump(provenance(seed), f, indent=2)
