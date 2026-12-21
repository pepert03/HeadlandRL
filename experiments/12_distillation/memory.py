"""Distilled network WITH MEMORY (experiment 12, second part).

The memoryless network stays at 81-82 % even if the data are doubled: once it stops it does not start again,
because the planner remembers what it was doing (which policy it was following, how much of a reversing manoeuvre
remains) and the network does not. This network also receives the history of the last 32 steps (what was observed
and the command executed at each one), the same one the step-F student uses, summarised by a convolutional
encoder. And it learns, besides the planner's command, what the planner was doing: following a policy, stopped
or in a recovery manoeuvre.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from headland_rl.adaptation import BASE_DIM, PRIV_DIM, ROW_DIM, HistoryEncoder  # noqa: E402
from headland_rl.legacy import remap_state_dict  # noqa: E402

INPUT_DIM = BASE_DIM + PRIV_DIM  # 19: base observation, map geometry and identified vehicle
MODES = ("pol", "stop", "recc")  # what the planner does: follow a policy, stop or recover


class MemoryNetwork(nn.Module):
    def __init__(self, hist: int = 32, latent: int = 32, hidden: tuple[int, ...] = (256, 256)):
        super().__init__()
        self.hist, self.latent, self.hidden = hist, latent, tuple(hidden)
        self.enc = HistoryEncoder(hist, latent)
        layers, n = [], INPUT_DIM + latent
        for h in hidden:
            layers += [nn.Linear(n, h), nn.Tanh()]
            n = h
        self.body = nn.Sequential(*layers)
        self.action = nn.Linear(n, 2)
        self.mode = nn.Linear(n, len(MODES))

    def forward(self, x: torch.Tensor, hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, 19); hist (B, H, 14), oldest row first. Returns the command and the mode logits."""
        h = self.body(torch.cat([x, self.enc(hist)], dim=1))
        return self.action(h), self.mode(h)

    @torch.no_grad()
    def act(self, x: np.ndarray, hist: np.ndarray) -> np.ndarray:
        a, _ = self(torch.as_tensor(x[None], dtype=torch.float32), torch.as_tensor(hist[None], dtype=torch.float32))
        return np.clip(a[0].numpy(), -1.0, 1.0)


def save(path: Path, net: MemoryNetwork, meta: dict) -> None:
    torch.save({"state_dict": net.state_dict(),
                "meta": {"hist": net.hist, "latent": net.latent, "hidden": list(net.hidden), **meta}}, path)


def load(path: str) -> MemoryNetwork:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    net = MemoryNetwork(m["hist"], m["latent"], tuple(m["hidden"]))
    net.load_state_dict(remap_state_dict(ck["state_dict"]))  # also models saved before the translation
    return net.eval()


def history_from_obs(obs: np.ndarray, hist: int = 32) -> np.ndarray:
    """The history (H, 14) as it comes in the step-F environment observation (HistoryObs)."""
    return np.asarray(obs, np.float32)[INPUT_DIM:INPUT_DIM + hist * ROW_DIM].reshape(hist, ROW_DIM)


def windows(rows: np.ndarray, t: np.ndarray, idx: np.ndarray, hist: int) -> np.ndarray:
    """History the network saw at each step `idx`: the previous `hist` rows of its episode (zeros before the
    start). `rows` (N, 14) = (base observation, executed command) of all steps; `t`, step within the
    episode. It is the same window that HistoryObs builds."""
    offsets = np.arange(-hist, 0)
    src = idx[:, None] + offsets[None]
    valid = offsets[None] >= -t[idx][:, None]
    out = rows[np.where(valid, src, 0)]
    out[~valid] = 0.0
    return out
