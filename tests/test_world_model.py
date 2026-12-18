import torch

from onebrain.world_model.dynamics import LatentDynamics
from onebrain.world_model.encoder import TinyEncoder
from onebrain.world_model.io import load_world_model, save_world_model
from onebrain.world_model.latent_data import LatentRolloutDataset, goal_latents, latent_stats, synthetic_cache
from onebrain.world_model.selector import WorldModelSelector
from omegaconf import OmegaConf


def test_rollout_dataset_never_crosses_episodes():
    c = synthetic_cache(eid=3, action_dim=2, n_episodes=5, ep_len=30)
    ds = LatentRolloutDataset(c, chunk_size=4, horizon=3)
    ep = c["episode"]
    for t in ds.starts.tolist():
        assert ep[t] == ep[t + 12]
    s = ds[0]
    assert s["actions"].shape == (3, 4, 14) and s["targets"].shape[0] == 3


def test_world_model_learns_and_beats_copy_baseline():
    torch.manual_seed(0)
    c = synthetic_cache(eid=3, action_dim=2, n_episodes=20, ep_len=40, n_tokens=4, latent_dim=8)
    ds = LatentRolloutDataset(c, chunk_size=4, horizon=2)
    dyn = LatentDynamics(8, 4, chunk_size=4, d_model=64, n_layers=2, n_heads=4, dropout=0.0)
    dyn.set_latent_stats(*latent_stats([c]))
    opt = torch.optim.AdamW(dyn.parameters(), lr=1e-3)
    loader = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
    for _ in range(15):
        for b in loader:
            loss, _ = dyn.rollout_loss(dyn.standardize(b["z0"]), b["actions"], dyn.standardize(b["targets"]), b["eid"])
            opt.zero_grad()
            loss.backward()
            opt.step()
    dyn.eval()
    with torch.no_grad():
        full = next(iter(torch.utils.data.DataLoader(ds, batch_size=len(ds))))
        _, m = dyn.rollout_loss(dyn.standardize(full["z0"]), full["actions"], dyn.standardize(full["targets"]), full["eid"])
    assert m["wm/mse_step2"] < 0.5 * m["wm/copy_baseline_step2"]


def test_selector_prefers_candidate_that_reaches_goal():
    """Hand-built dynamics: z_next = z + mean(action). Goal = z0 + 1. Candidate with action 1 wins."""
    dyn = LatentDynamics(4, 2, chunk_size=3, d_model=16, n_layers=1, n_heads=2)

    class Shift(torch.nn.Module):
        def forward(self, z, a, eid):
            return z + a[..., :1].mean(1, keepdim=True)

    enc = TinyEncoder(grid=1, out_dim=4)
    img = torch.zeros(3, 8, 8, dtype=torch.uint8)
    z0 = enc(img.unsqueeze(0))
    sel = WorldModelSelector(dyn, enc, goals={0: z0[0:1] + 1.0}, exec_steps=3)
    sel.dyn = Shift()
    sel.dyn.z_mean = dyn.z_mean
    sel.dyn.chunk = 3
    sel.dyn.standardize = lambda z: z
    cands = torch.zeros(3, 8, 14)
    cands[0, :, 0], cands[1, :, 0], cands[2, :, 0] = -1.0, 1.0, 0.3
    best, costs = sel.select(img, cands, eid=0)
    assert best == 1 and costs[1] < 1e-6


def test_world_model_save_load(tmp_path):
    c = synthetic_cache(eid=3, action_dim=2, n_episodes=3, ep_len=20, n_tokens=4, latent_dim=8)
    mc = OmegaConf.create({"chunk_size": 4, "horizon": 2, "d_model": 32, "n_layers": 1, "n_heads": 2, "dropout": 0.0})
    dyn = LatentDynamics(8, 4, **mc)
    save_world_model(tmp_path / "wm.pt", dyn, mc, OmegaConf.create({"type": "tiny", "grid": 2, "out_dim": 8}),
                     {3: goal_latents(c)}, step=0)
    d2, enc, goals = load_world_model(tmp_path / "wm.pt")
    assert d2.chunk == 4 and 3 in goals and goals[3].shape == (3, 4, 8)
