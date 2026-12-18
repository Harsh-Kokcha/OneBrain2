"""Registry of robot embodiments.

Each embodiment has its own action / state dimensionality. The unified model works in a
padded space of size MAX_ACTION_DIM / MAX_STATE_DIM; the masks below say which dims are real.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass(frozen=True)
class Embodiment:
    name: str
    eid: int                     # integer id used for embeddings / adapters
    action_dim: int
    state_dim: int
    fps: int
    repo_id: str                 # LeRobot dataset on the HF hub
    image_key: str               # camera used as model input
    state_key: str
    instruction: str             # language instruction fed to the VLM
    env_id: str | None = None    # gymnasium id for closed-loop eval
    env_package: str | None = None
    env_kwargs: dict = field(default_factory=dict)
    max_episode_steps: int = 300


EMBODIMENTS: dict[str, Embodiment] = {
    "pusht": Embodiment(
        name="pusht",
        eid=0,
        action_dim=2,
        state_dim=2,
        fps=10,
        repo_id="lerobot/pusht",
        image_key="observation.image",
        state_key="observation.state",
        instruction="push the T-shaped block onto the green target",
        env_id="gym_pusht/PushT-v0",
        env_package="gym_pusht",
        env_kwargs={"obs_type": "pixels_agent_pos"},
        max_episode_steps=300,
    ),
    "aloha_insertion": Embodiment(
        name="aloha_insertion",
        eid=1,
        action_dim=14,
        state_dim=14,
        fps=50,
        repo_id="lerobot/aloha_sim_insertion_human",
        image_key="observation.images.top",
        state_key="observation.state",
        instruction="insert the peg into the socket",
        env_id="gym_aloha/AlohaInsertion-v0",
        env_package="gym_aloha",
        env_kwargs={"obs_type": "pixels_agent_pos"},
        max_episode_steps=400,
    ),
    "aloha_transfer": Embodiment(
        name="aloha_transfer",
        eid=2,
        action_dim=14,
        state_dim=14,
        fps=50,
        repo_id="lerobot/aloha_sim_transfer_cube_human",
        image_key="observation.images.top",
        state_key="observation.state",
        instruction="pick up the cube and hand it to the other arm",
        env_id="gym_aloha/AlohaTransferCube-v0",
        env_package="gym_aloha",
        env_kwargs={"obs_type": "pixels_agent_pos"},
        max_episode_steps=400,
    ),
    # Synthetic embodiments for CPU smoke tests (no downloads needed).
    "synth_2d": Embodiment("synth_2d", 3, 2, 2, 10, "", "image", "state", "move the dot to the corner"),
    "synth_14d": Embodiment("synth_14d", 4, 14, 14, 10, "", "image", "state", "move both arms"),
}

MAX_ACTION_DIM = max(e.action_dim for e in EMBODIMENTS.values())
MAX_STATE_DIM = max(e.state_dim for e in EMBODIMENTS.values())
NUM_EMBODIMENTS = len(EMBODIMENTS)


def get(name: str) -> Embodiment:
    if name not in EMBODIMENTS:
        raise KeyError(f"unknown embodiment {name!r}; known: {sorted(EMBODIMENTS)}")
    return EMBODIMENTS[name]


def by_id(eid: int) -> Embodiment:
    for e in EMBODIMENTS.values():
        if e.eid == eid:
            return e
    raise KeyError(eid)


def dim_mask(dim: int, max_dim: int) -> torch.Tensor:
    m = torch.zeros(max_dim, dtype=torch.bool)
    m[:dim] = True
    return m


def pad_last(x: torch.Tensor, max_dim: int) -> torch.Tensor:
    """Zero-pad the last dimension up to max_dim."""
    d = x.shape[-1]
    if d == max_dim:
        return x
    pad = torch.zeros(*x.shape[:-1], max_dim - d, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=-1)
