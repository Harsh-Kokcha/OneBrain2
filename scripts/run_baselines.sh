#!/usr/bin/env bash
# Milestone 1: reproduce documented open-source baselines with LeRobot's own trainers.
# These are the numbers OneBrain has to beat, trained on the SAME datasets and evaluated
# on the SAME simulators.
#
# Usage (on a GPU machine):  bash scripts/run_baselines.sh [seed ...]
#
# Flags follow the lerobot CLI as of v0.3/v0.4 (`lerobot-train`, `lerobot-eval`). If your
# installed version differs, `lerobot-train --help` shows the current flag names; older
# versions use `python -m lerobot.scripts.train` with the same --policy/--dataset/--env flags.
set -euo pipefail
SEEDS=("${@:-0 1 2}")
OUT=runs/baselines

for SEED in ${SEEDS[@]}; do
  # Diffusion Policy on PushT (reference setup from the Diffusion Policy paper / LeRobot docs)
  lerobot-train \
    --policy.type=diffusion --policy.push_to_hub=false \
    --dataset.repo_id=lerobot/pusht \
    --env.type=pusht \
    --steps=100000 --batch_size=64 --seed=${SEED} \
    --eval.n_episodes=50 --eval_freq=25000 \
    --output_dir=${OUT}/diffusion_pusht/seed${SEED}

  # ACT on ALOHA sim insertion (reference setup from the ACT paper / LeRobot docs)
  lerobot-train \
    --policy.type=act --policy.push_to_hub=false \
    --dataset.repo_id=lerobot/aloha_sim_insertion_human \
    --env.type=aloha --env.task=AlohaInsertion-v0 \
    --steps=100000 --batch_size=8 --seed=${SEED} \
    --eval.n_episodes=50 --eval_freq=25000 \
    --output_dir=${OUT}/act_aloha_insertion/seed${SEED}
done

# Final evaluation of each baseline with the same episode count used for OneBrain:
#   lerobot-eval --policy.path=${OUT}/act_aloha_insertion/seed0/checkpoints/last/pretrained_model \
#                --env.type=aloha --env.task=AlohaInsertion-v0 --eval.n_episodes=50 --eval.batch_size=10
# Record success rates in report/REPORT.md next to the published numbers.
