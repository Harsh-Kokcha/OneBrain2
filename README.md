# OneBrain: one VLA checkpoint, two robots, plus a world model that picks the action

A Vision-Language-Action (VLA) policy that controls **two robots with different action spaces**
(PushT, 2-D, and bimanual ALOHA, 14-D) **from a single checkpoint**. On top of it sits a latent
**world action model** that imagines the outcome of candidate action chunks and executes the
best one. Every design choice is backed by a seeded ablation with confidence intervals.

```
 image ─┐                                          ┌─> action chunk (H × 14, masked to the robot's dims)
        ├─> SmolVLM2 (LoRA, 16 layers) ─> prefix ──┤
 text  ─┘                       state ─> token ────┤   flow-matching action expert (from scratch)
                          embodiment ─> token ─────┘
                                   │
   N candidate chunks ─> DINOv2 latent world model ─> imagined outcome vs. goal ─> execute best
```

> **Status:** code complete and unit-tested on CPU. The results tables in
> [report/REPORT.md](report/REPORT.md) are empty until the GPU runs below have been done.
> Never fill them in by hand.

## What is in here

| Component | File | Notes |
|---|---|---|
| Unified data format, per-robot padding + masks | `onebrain/data/` | LeRobot hub datasets, episode-level train/val split, mixture sampler with explicit weights |
| VLM backbone (frozen / LoRA / full) | `onebrain/models/backbone.py` | SmolVLM2-256M, LM truncated to 16 layers (SmolVLA-style). Scratch CNN for the "does pretraining matter" ablation |
| Cross-embodiment conditioning | `onebrain/models/embodiment.py` | `pad_mask`, `embodiment_token`, `per_embodiment_io` |
| Action heads, from scratch | `onebrain/models/action_heads.py` | flow matching (π0-style), discrete bins (RT-2-style), L1 regression (ACT-style) |
| World action model | `onebrain/world_model/` | frozen DINOv2 patch latents (DINO-WM-style), residual transformer dynamics, multi-step rollout loss, copy-frame baseline |
| Action selection | `onebrain/world_model/selector.py` | best-of-N: policy samples N chunks, WM imagines each, pick the one closest to demo goal latents |
| Experiment management | `onebrain/utils/repro.py`, `configs/` | Hydra configs; every run saves resolved config + git commit + dirty flag + library versions + seed |
| Ablations | `configs/sweeps/*.yaml`, `scripts/run_sweep.py` | resumable; seed-level t-intervals, episode bootstrap, paired tests |
| Baselines | `scripts/run_baselines.sh` | Diffusion Policy (PushT), ACT (ALOHA) via LeRobot |

## Quick start (CPU, no downloads, ~2 minutes)

```bash
conda create -n onebrain python=3.11 -y && conda activate onebrain
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q                                              # unit tests
python scripts/run_sweep.py configs/sweeps/smoke.yaml  # train -> eval -> results, on synthetic data
python scripts/aggregate_results.py results/smoke
```

## Full pipeline (GPU: Kaggle, Colab or a rented A100)

```bash
pip install -e ".[sim,track,dev]"        # lerobot, gym-pusht, gym-aloha, wandb

# Milestone 1: baselines to beat
bash scripts/run_baselines.sh 0 1 2

# Milestone 2: the VLA + its ablations
python scripts/train_policy.py wandb.enabled=true                 # main model, one seed
python scripts/run_sweep.py configs/sweeps/cross_embodiment.yaml  # 3 strategies x 3 seeds
python scripts/run_sweep.py configs/sweeps/finetune_mode.yaml
python scripts/run_sweep.py configs/sweeps/action_head.yaml
python scripts/run_sweep.py configs/sweeps/chunk_size.yaml
python scripts/run_sweep.py configs/sweeps/data_mixture.yaml
python scripts/run_sweep.py configs/sweeps/backbone.yaml

# Milestone 3: world model + action selection
python scripts/cache_latents.py --embodiment pusht
python scripts/cache_latents.py --embodiment aloha_insertion
python scripts/train_world_model.py
python scripts/run_sweep.py configs/sweeps/wm_selection.yaml
python scripts/aggregate_results.py results/wm_selection --paired-baseline policy_only

# Tables for the report
for d in results/*/; do python scripts/aggregate_results.py "$d"; done
```

Use `--dry-run` on any sweep to print its commands (handy for pasting into notebook cells), and
`--only <variant> --seeds 0` to run a slice. Sweeps skip finished runs, so a dropped Kaggle
session resumes where it stopped.

### Running on Kaggle / Colab

```bash
!git clone https://github.com/<you>/onebrain-vla && cd onebrain-vla && pip install -q -e ".[sim,track,dev]"
!cd onebrain-vla && pytest -q                                  # confirm the environment first
!cd onebrain-vla && python scripts/train_policy.py train.steps=500 output_root=/kaggle/working/runs   # time it
```

- Write `runs/` and `results/` to persistent storage (`/kaggle/working`, or Google Drive on Colab).
  Sweeps are resumable, so a timed-out session continues where it stopped.
- T4 GPUs (Kaggle free tier) have no bf16. The code falls back to fp32 automatically; use
  `train.batch_size=16 train.grad_accum=2` if memory is tight.
- `num2words` is required by the SmolVLM processor (installed by `pip install -e .`).

### Compute budget (estimates, check against your own throughput)

Run one short job first (`train.steps=500`), read `perf/steps_per_sec` from `metrics.jsonl`, and
multiply out before launching a sweep. Every sweep is 3 seeds × its variants, so it is the
sweeps, not the single model, that cost money. If budget is tight: run all variants with seed 0,
then add seeds 1–2 only for the variants that matter for the headline claims.

## Reproducibility rules this repo enforces

1. **Episode-level splits** with a fixed `split_seed`, shared by the policy and world model.
2. **Normalization stats inside the checkpoint**, so evaluation cannot use different stats.
3. **Identical evaluation start states**: episode *i* uses env seed `1000 + i` for every model,
   which makes paired comparisons valid.
4. **Provenance per run**: `config.yaml` + `provenance.json` (git commit, dirty flag, versions).
   Commit before launching a sweep you plan to report.
5. **Three seeds minimum** for any reported number, with intervals. One-seed results go in the
   report as "preliminary".

## Layout

```
configs/        Hydra configs: data/, model/, sweeps/, train_policy, train_wm, eval
onebrain/       library code: data, models, world_model, eval, utils
scripts/        train_policy, train_world_model, cache_latents, evaluate, run_sweep, aggregate_results, run_baselines.sh
tests/          pytest suite (CPU, synthetic data)
report/         technical report template
```

## References

- π0 (Black et al., 2024): flow-matching action expert on a VLM
- SmolVLA (Shukor et al., 2025): small VLA, truncated VLM layers
- OpenVLA (Kim et al., 2024), RT-2 (Brohan et al., 2023): discretized action tokens
- ACT / ALOHA (Zhao et al., 2023): action chunking, sim insertion task
- Diffusion Policy (Chi et al., 2023): PushT benchmark
- DINO-WM (Zhou et al., 2024): world models on frozen DINOv2 features for planning
- LeRobot (Cadene et al., 2024): datasets, simulators, baseline implementations
