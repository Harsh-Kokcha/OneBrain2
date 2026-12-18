"""Encode every frame of a LeRobot dataset with a frozen encoder and cache the latents.

  python scripts/cache_latents.py --embodiment pusht --grid 4
  python scripts/cache_latents.py --embodiment aloha_insertion --grid 4
  python scripts/cache_latents.py --embodiment synth_2d --synthetic      # toy cache, no download
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from onebrain.data import embodiments as E
from onebrain.world_model.encoder import build_encoder
from onebrain.world_model.latent_data import synthetic_cache


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embodiment", required=True)
    ap.add_argument("--encoder", default="dino", choices=["dino", "tiny"])
    ap.add_argument("--model-name", default="facebook/dinov2-small")
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    emb = E.get(args.embodiment)
    out = Path(args.out or f"cache/{emb.name}_{args.encoder}_g{args.grid}.pt")
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        cache = synthetic_cache(emb.eid, emb.action_dim, n_tokens=args.grid * args.grid)
        cache["encoder_cfg"] = {"type": "tiny", "grid": args.grid, "out_dim": cache["latents"].shape[-1]}
        torch.save(cache, out)
        print(f"wrote synthetic cache {out}  latents {tuple(cache['latents'].shape)}")
        return

    from onebrain.data.dataset import _import_lerobot

    LeRobotDataset, LeRobotDatasetMetadata = _import_lerobot()
    meta = LeRobotDatasetMetadata(emb.repo_id)
    episodes = list(range(meta.total_episodes if args.max_episodes is None else min(args.max_episodes, meta.total_episodes)))
    ds = LeRobotDataset(emb.repo_id, episodes=episodes)

    enc_cfg = {"type": args.encoder, "grid": args.grid}
    if args.encoder == "dino":
        enc_cfg["model_name"] = args.model_name
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = build_encoder(OmegaConf.create(enc_cfg)).to(device)

    def collate(items):
        return {
            "image": torch.stack([it[emb.image_key] for it in items]),
            "action": torch.stack([it["action"] for it in items]),
            "episode": torch.stack([torch.as_tensor(it["episode_index"]) for it in items]),
            "frame": torch.stack([torch.as_tensor(it["frame_index"]) for it in items]),
        }

    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate)
    lat, act, ep, fr = [], [], [], []
    for i, b in enumerate(loader):
        lat.append(encoder(b["image"].to(device)).half().cpu())
        act.append(b["action"].float())
        ep.append(b["episode"].long())
        fr.append(b["frame"].long())
        if i % 20 == 0:
            print(f"  batch {i}/{len(loader)}")

    episode, frame = torch.cat(ep), torch.cat(fr)
    order = torch.argsort(episode * 1_000_000 + frame)   # guarantee contiguous, time-ordered episodes
    cache = {
        "latents": torch.cat(lat)[order],
        "actions": torch.cat(act)[order],
        "episode": episode[order],
        "eid": emb.eid,
        "a_min": torch.as_tensor(meta.stats["action"]["min"]).float(),
        "a_max": torch.as_tensor(meta.stats["action"]["max"]).float(),
        "encoder_cfg": enc_cfg,
    }
    torch.save(cache, out)
    print(f"wrote {out}  latents {tuple(cache['latents'].shape)}")


if __name__ == "__main__":
    main()
