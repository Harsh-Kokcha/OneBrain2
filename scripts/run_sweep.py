"""Run an ablation sweep: every variant x every seed -> train -> evaluate on each embodiment.

  python scripts/run_sweep.py configs/sweeps/cross_embodiment.yaml --dry-run   # print commands
  python scripts/run_sweep.py configs/sweeps/cross_embodiment.yaml             # run (resumable)
  python scripts/run_sweep.py configs/sweeps/cross_embodiment.yaml --only pad_mask --seeds 0

Results land in results/<sweep>/<variant>/seed<k>/eval_<embodiment>.json, which
scripts/aggregate_results.py turns into tables with confidence intervals.
Eval-only sweeps (key `checkpoint:` in the yaml) skip training and vary eval overrides,
e.g. the world-model action-selection ablation.
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def run(cmd: list[str], dry: bool) -> None:
    print("$ " + " ".join(shlex.quote(c) for c in cmd), flush=True)
    if not dry:
        subprocess.run(cmd, check=True, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="variant names to run")
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    sw = OmegaConf.load(args.sweep)
    seeds = args.seeds if args.seeds is not None else list(sw.seeds)
    py = sys.executable
    eval_only = "checkpoint" in sw

    for variant, spec in sw.variants.items():
        if args.only and variant not in args.only:
            continue
        # A variant is either a list of overrides, or {train: [...], eval: [...], embodiments: [...]}
        if OmegaConf.is_list(spec):
            train_ov, eval_ov, embs = (list(spec), [], None) if not eval_only else ([], list(spec), None)
        else:
            train_ov, eval_ov, embs = list(spec.get("train", [])), list(spec.get("eval", [])), spec.get("embodiments")
        embs = list(embs) if embs is not None else list(sw.eval.embodiments)
        for seed in seeds:
            res_dir = ROOT / "results" / sw.name / variant / f"seed{seed}"
            run_name = f"{sw.name}/{variant}"
            if eval_only:
                ckpt = str(sw.checkpoint).format(seed=seed)
            else:
                ckpt = f"{sw.get('output_root', 'runs')}/{run_name}/seed{seed}/final.pt"
                if not (ROOT / ckpt).exists():
                    run([py, "scripts/train_policy.py", *sw.base, *train_ov, f"run_name={run_name}", f"seed={seed}"], args.dry_run)
                else:
                    print(f"[sweep] exists, skipping training: {ckpt}")
            if args.skip_eval:
                continue
            for emb in embs:
                out = res_dir / f"eval_{emb}.json"
                if out.exists():
                    print(f"[sweep] exists, skipping eval: {out}")
                    continue
                run([py, "scripts/evaluate.py", f"checkpoint={ckpt}", f"embodiment={emb}", f"output={out.as_posix()}",
                     *sw.eval.get("overrides", []), *eval_ov], args.dry_run)


if __name__ == "__main__":
    main()
