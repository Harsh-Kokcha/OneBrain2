"""Evaluate a policy checkpoint in simulation (see configs/eval.yaml)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hydra
import torch
from omegaconf import DictConfig

from onebrain.eval.rollout import run_episodes
from onebrain.models.policy import load_checkpoint
from onebrain.utils.repro import provenance, seed_everything


@hydra.main(config_path="../configs", config_name="eval", version_base=None)
def main(cfg: DictConfig) -> None:
    seed_everything(cfg.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cfg.device == "auto" else cfg.device)
    ckpt = Path(cfg.checkpoint)
    policy = load_checkpoint(ckpt).to(device)

    selector, n_cand = None, 1
    if cfg.selection.enabled:
        from onebrain.world_model.io import load_world_model
        from onebrain.world_model.selector import WorldModelSelector

        dyn, enc, goals = load_world_model(cfg.selection.world_model, device)
        selector = WorldModelSelector(dyn, enc, goals, exec_steps=cfg.n_action_steps)
        n_cand = cfg.selection.num_candidates

    result, videos = run_episodes(policy, cfg.embodiment, cfg.n_episodes, cfg.n_action_steps, cfg.image_size, device,
                                  seed=cfg.seed, num_candidates=n_cand, selector=selector, flow_steps=cfg.flow_steps,
                                  save_frames=cfg.save_videos)
    suffix = f"_wm{n_cand}" if selector is not None else ""
    out = Path(cfg.output) if cfg.output else ckpt.parent / f"eval_{cfg.embodiment}{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.update({"checkpoint": str(ckpt), "num_candidates": n_cand, "world_model": cfg.selection.world_model if selector else None,
                   "n_action_steps": cfg.n_action_steps, "eval_seed": cfg.seed, "provenance": provenance(cfg.seed)})
    out.write_text(json.dumps(result, indent=2))
    print(f"[eval] {cfg.embodiment}: success {result['success_rate']:.3f} over {cfg.n_episodes} episodes -> {out}")

    if videos:
        try:
            import imageio

            from onebrain.data.embodiments import get

            fps = get(cfg.embodiment).fps
            for i, v in enumerate(videos):
                imageio.mimsave(out.with_name(f"{out.stem}_ep{i}.mp4"), list(v), fps=fps)
        except Exception as e:  # noqa: BLE001 - videos are a nice-to-have
            print(f"[eval] could not write videos: {e}")


if __name__ == "__main__":
    main()
