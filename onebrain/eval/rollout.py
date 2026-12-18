"""Closed-loop rollouts with receding-horizon action chunking and optional world-model selection."""
from __future__ import annotations

import time
from collections import deque

import numpy as np
import torch

from ..data import embodiments as E
from .envs import make_env, obs_to_batch


@torch.no_grad()
def run_episodes(policy, embodiment: str, n_episodes: int, n_action_steps: int, image_size: int, device,
                 seed: int = 1000, num_candidates: int = 1, selector=None, flow_steps: int | None = None,
                 save_frames: int = 0, env_kwargs: dict | None = None) -> dict:
    emb = E.get(embodiment)
    env = make_env(embodiment, **(env_kwargs or {}))
    policy.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    episodes, videos = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        queue: deque = deque()
        success, total_r, max_r, steps, frames = False, 0.0, -np.inf, 0, []
        sel_margin = []
        t0 = time.time()
        while True:
            if not queue:
                batch = obs_to_batch(obs, embodiment, image_size, device)
                kw = {"num_steps": flow_steps} if flow_steps else {}
                norm, raw = policy.predict(batch, num_samples=num_candidates, generator=gen, **kw)
                pick = 0
                if selector is not None and num_candidates > 1:
                    pick, costs = selector.select(batch["image"][0], norm[0], emb.eid)
                    sel_margin.append(float(costs.mean() - costs.min()))
                chunk = raw[0, pick, :n_action_steps, : emb.action_dim].float().cpu().numpy()
                queue.extend(chunk)
            if ep < save_frames:
                pix = obs["pixels"]
                frames.append(pix[emb.image_key.split(".")[-1]] if isinstance(pix, dict) else pix)
            obs, r, term, trunc, info = env.step(queue.popleft())
            steps += 1
            total_r += float(r)
            max_r = max(max_r, float(r))
            success = success or bool(info.get("is_success", False))
            if term or trunc or success:
                break
        episodes.append({"episode": ep, "success": success, "return": total_r, "max_reward": max_r, "steps": steps,
                         "seconds": time.time() - t0, "selection_margin": float(np.mean(sel_margin)) if sel_margin else None})
        if frames:
            videos.append(np.stack(frames))
        print(f"  ep {ep:3d}  success={success}  max_r={max_r:.3f}  steps={steps}")
    env.close()
    succ = [e["success"] for e in episodes]
    return {
        "embodiment": embodiment,
        "n_episodes": n_episodes,
        "success_rate": float(np.mean(succ)),
        "mean_max_reward": float(np.mean([e["max_reward"] for e in episodes])),
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "episodes": episodes,
    }, videos
