# OneBrain: Cross-Embodiment VLA Fine-Tuning with World-Model Action Selection

*Technical report. Fill each section from `results/*/summary.md`. Every number must come from a
run directory whose `provenance.json` shows a clean git commit.*

## Abstract
<!-- 4-5 sentences: problem, method, headline result with CI, one key finding from the ablations. -->

## 1. Problem
One model for robots with different action dimensionality (PushT 2-D, ALOHA 14-D). Questions:
1. Which conditioning strategy lets one network serve both? (§4.1)
2. Does joint training transfer or interfere? (§4.2)
3. What does the pretrained VLM contribute, and how should it be fine-tuned? (§4.3, §4.4)
4. Can a learned world model improve a trained policy at test time? (§5)

## 2. Setup
- **Data:** `lerobot/pusht` (206 episodes), `lerobot/aloha_sim_insertion_human` (50 episodes). Check
  the episode counts against the dataset cards. 10% of episodes held out for validation, `split_seed=0`.
- **Evaluation:** 50 episodes per (model, robot, seed), env seeds 1000–1049, success = env `is_success`.
- **Seeds:** 3 training seeds per configuration. Report mean ± 95% t-interval and pooled-episode bootstrap.
- **Compute:** GPU type, hours per run, total spend.

## 3. Method
- Backbone: SmolVLM2-256M, LM truncated to 16 layers, LoRA r=16 on attention projections.
- Action expert: 6-layer transformer decoder, flow matching, chunk H=16, 10 Euler steps at inference.
- Cross-embodiment: padding to 14 dims with loss masks + learned embodiment token (default).
- World model: frozen DINOv2-small, 4×4 pooled patch latents, residual transformer dynamics over
  8-step action chunks, 3-step rollout loss. Selection: best-of-N by distance to demo goal latents.

## 4. Policy results

### 4.0 Baselines vs OneBrain
| Model | PushT success | ALOHA insertion success | #checkpoints |
|---|---|---|---|
| Diffusion Policy (ours, reproduced) | | n/a | 1 per task |
| ACT (ours, reproduced) | n/a | | 1 per task |
| Published (cite source + number) | | | |
| **OneBrain (one checkpoint)** | | | **1** |

### 4.1 Cross-embodiment conditioning (`results/cross_embodiment`)
<!-- paste table; 2-3 sentences of interpretation -->

### 4.2 Data mixture: transfer or interference? (`results/data_mixture`)

### 4.3 Pretrained VLM vs scratch CNN (`results/backbone`)

### 4.4 Frozen vs LoRA vs full fine-tuning (`results/finetune_mode`)
Include trainable parameter counts and step time.

### 4.5 Action head: flow vs discrete vs regression (`results/action_head`)

### 4.6 Action chunk length (`results/chunk_size`)

## 5. World model

### 5.1 Prediction quality
Validation latent MSE at rollout steps 1-3 vs the copy-last-frame baseline (`val/wm/*` in
`runs/wm__*/seed0/metrics.jsonl`). A model that does not beat copy-frame has learned nothing.

### 5.2 Reproduction of a published result
Name the paper, the exact number reproduced, our number, and every difference in setup.

### 5.3 Action selection (`results/wm_selection`, paired against `policy_only`)
| Candidates | PushT Δ success | ALOHA Δ success |
|---|---|---|

## 6. What did not work
<!-- Honest list. Reviewers trust this section more than any other. -->

**Loss weighting across embodiments (found during development, on synthetic data).** The first
version averaged the masked action loss over all valid (step, dim) entries in the batch. In a
mixed batch a 14-D sample then contributes 7x more entries than a 2-D sample, so the 2-D robot
received ~1/8 of the gradient. On the synthetic two-robot task this gave 100% success on the
14-D robot and 0% on the 2-D robot; normalizing per sample first (then averaging over the batch)
raised the 2-D robot to 70% with no change on the 14-D robot (1 seed, 10 episodes: preliminary).
`tests/test_policy.py::test_each_sample_weighs_equally_regardless_of_action_dim` guards it.
TODO on real data: run `pad_mask` with both weightings and report the gap on PushT.

## 7. Limitations and next steps
- Simulation only; two embodiments; goal specified by demo final frames.
- Next: real SO-101 arm data as a third embodiment; learned value head instead of goal distance;
  CEM refinement of candidates in latent space.

## Appendix: reproduce any table
```bash
git checkout <commit from provenance.json>
python scripts/run_sweep.py configs/sweeps/<sweep>.yaml
python scripts/aggregate_results.py results/<sweep>
```
