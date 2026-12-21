"""World-model data: rebuilds the full observation of the F_pert environment (467 numbers)
from the steps stored by collect_data.py, and provides K-step windows for training.

Observation at t: [obs19_t, history], with history = rows (base obs_j, action_j) for
j = t-H .. t-1, oldest first and zeros before the start of the episode (like HistoryObs).
"""
from __future__ import annotations

import numpy as np
import torch

from headland_rl.adaptation import BASE_DIM, ROW_DIM


class WorldData:
    def __init__(self, paths: list[str], history_len: int = 32):
        parts = [np.load(p) for p in paths]
        cat = lambda k: np.concatenate([d[k] for d in parts])  # noqa: E731
        # episode identifiers unique across files
        eps, ep_offset = [], 0
        for d in parts:
            eps.append(d["episode"] + ep_offset)
            ep_offset += int(d["episode"].max()) + 1
        self.episode = np.concatenate(eps)
        self.obs19 = torch.as_tensor(cat("obs19"))
        self.next19 = torch.as_tensor(cat("next19"))
        self.act = torch.as_tensor(cat("act"))
        self.collided = torch.as_tensor(cat("collided").astype(np.float32))
        self.goal = torch.as_tensor(cat("goal"))
        self.end = cat("term") | cat("trunc")
        self.end_t = torch.as_tensor(self.end)
        self.driver, self.noise = cat("driver"), cat("noise")
        self.H = history_len
        n = len(self.episode)
        start = np.r_[True, self.episode[1:] != self.episode[:-1]]
        self.ep_start = torch.as_tensor(np.maximum.accumulate(np.where(start, np.arange(n), 0)))
        self.rows = torch.cat([self.obs19[:, :BASE_DIM], self.act], 1)  # (n, ROW_DIM)
        self.n = n

    def _history(self, i: torch.Tensor, upto_incl: bool) -> torch.Tensor:
        """History (B, H*ROW_DIM) of the observation at i (upto_incl=False) or of the next one (True)."""
        last = i if upto_incl else i - 1                      # last row included
        j = last[:, None] - torch.arange(self.H - 1, -1, -1)[None]  # (B, H), oldest first
        ok = j >= self.ep_start[i][:, None]
        rows = self.rows[j.clamp(min=0)] * ok[..., None]
        return rows.reshape(len(i), self.H * ROW_DIM)

    def obs(self, i: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.obs19[i], self._history(i, False)], 1)

    def next_obs(self, i: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.next19[i], self._history(i, True)], 1)

    def frame_indices(self, episodes: np.ndarray | None = None) -> np.ndarray:
        """Steps (window starts) of those episodes. The window i..i+K-1 may cross the end of the
        episode: later steps are masked with alive()."""
        idx = np.arange(self.n)
        return idx if episodes is None else idx[np.isin(self.episode, episodes)]

    def alive(self, i: torch.Tensor, K: int) -> torch.Tensor:
        """(B, K): step i+k belongs to the episode of i (it has not ended earlier)."""
        end = self.end_t
        m = torch.ones(len(i), K, dtype=torch.bool)
        for k in range(1, K):
            prev = (i + k - 1).clamp(max=self.n - 1)
            m[:, k] = m[:, k - 1] & ~end[prev] & (i + k < self.n)
        return m

    def take(self, x: torch.Tensor, i: torch.Tensor, K: int) -> torch.Tensor:
        """x[i + k] for k < K (B, K, ...), with frame_indices clipped at the end (mask with alive)."""
        j = (i[:, None] + torch.arange(K)[None]).clamp(max=self.n - 1)
        return x[j]

    def split_episodes(self, frac_val: float = 0.1, seed: int = 0):
        u = np.unique(self.episode)
        rng = np.random.default_rng(seed)
        rng.shuffle(u)
        nv = int(len(u) * frac_val)
        return np.sort(u[nv:]), np.sort(u[:nv])
