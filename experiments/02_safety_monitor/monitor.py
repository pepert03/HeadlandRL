"""Step-by-step surprise of the JEPA predictor (shared by surprise.py and abort.py)."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from headland_rl.adaptation import ACT_DIM, StudentPolicy


class SurpriseMonitor:
    """Compares the history latent at t with the prediction made at t-K from
    z_{t-K} and the actions a_{t-K}..a_{t-1}."""

    def __init__(self, policy: StudentPolicy):
        self.policy = policy
        self.K = policy.student.jepa_horizon
        self.reset()

    def reset(self) -> None:
        self.z: deque = deque(maxlen=self.K + 1)  # z_{t-K} .. z_t
        self.a: deque = deque(maxlen=self.K)  # a_{t-K} .. a_{t-1}

    @torch.no_grad()
    def update(self, obs: np.ndarray, action: np.ndarray) -> float:
        """Current obs and the action about to be taken; surprise at this step (nan at the start)."""
        _, _, hist = self.policy.split(obs)
        z = self.policy.student.encoder(torch.as_tensor(hist, dtype=torch.float32))[0]
        self.z.append(z)
        surprise = float("nan")
        if len(self.z) == self.K + 1 and len(self.a) == self.K:
            acts = torch.as_tensor(np.array(self.a), dtype=torch.float32).reshape(1, self.K * ACT_DIM)
            prediction = self.policy.student.predictor(torch.cat([self.z[0][None], acts], dim=1))[0]
            surprise = float(1 - F.cosine_similarity(prediction, z, dim=0))
        self.a.append(np.clip(np.asarray(action, dtype=np.float32), -1, 1))
        return surprise


class PhysicalMonitor:
    """Alarm based on predicting the REAL MOTION (experiment 08): with the student's
    vehicle estimate (and the unmodelled dynamics set to zero, i.e. the nominal model),
    it predicts from t-K the motion over t-K+1..t with the actions taken and compares
    it with the observed one. Same interface as SurpriseMonitor: update(obs, action)."""

    def __init__(self, policy: StudentPolicy, phys_path: str):
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "08_jepa_bottleneck"))
        from identifiability import K, PhysPred, physical_windows

        self.K, self._windows = K, physical_windows
        ck = torch.load(phys_path, map_location="cpu", weights_only=False)
        self.model = PhysPred()
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.ystd = ck["ystd"]
        self.policy = policy
        self.n_mu = 14  # the physical predictor was trained with the E_full oracle (7 + 7)
        self.reset()

    def reset(self) -> None:
        self.rows: list[np.ndarray] = []
        self.mus: list[np.ndarray] = []

    @torch.no_grad()
    def update(self, obs: np.ndarray, action: np.ndarray) -> float:
        base = self.policy.split(obs)[0][0]
        mu_hat = self.policy.estimate(obs[None] if obs.ndim == 1 else obs)[0]
        mu = np.zeros(self.n_mu, np.float32)
        mu[:len(mu_hat)] = mu_hat[:self.n_mu]  # unmodelled dynamics = 0 (nominal vehicle)
        self.rows.append(np.concatenate([base, np.clip(np.asarray(action, np.float32), -1, 1)]).astype(np.float32))
        self.mus.append(mu)
        if len(self.rows) < self.K + 1:
            return float("nan")
        win = np.array(self.rows[-(self.K + 1):] + [self.rows[-1]])  # the last row is not used
        X, A, Y = self._windows(win)
        m = torch.as_tensor(self.mus[-(self.K + 1)])[None]
        prediction = self.model(m, torch.as_tensor(X), torch.as_tensor(A))
        return float(((prediction - torch.as_tensor(Y) / self.ystd) ** 2).mean())
