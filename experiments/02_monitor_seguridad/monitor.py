"""Sorpresa del predictor JEPA paso a paso (compartido por sorpresa.py y abortar.py)."""
from __future__ import annotations

from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from headland_rl.adaptation import ACT_DIM, StudentPolicy


class SurpriseMonitor:
    """Compara el latente del historial en t con la prediccion hecha en t-K a
    partir de z_{t-K} y las acciones a_{t-K}..a_{t-1}."""

    def __init__(self, policy: StudentPolicy):
        self.policy = policy
        self.K = policy.student.jepa_horizon
        self.reset()

    def reset(self) -> None:
        self.z: deque = deque(maxlen=self.K + 1)  # z_{t-K} .. z_t
        self.a: deque = deque(maxlen=self.K)  # a_{t-K} .. a_{t-1}

    @torch.no_grad()
    def update(self, obs: np.ndarray, action: np.ndarray) -> float:
        """Obs actual y accion que se va a tomar; sorpresa en este paso (nan al principio)."""
        _, _, hist = self.policy.split(obs)
        z = self.policy.student.encoder(torch.as_tensor(hist, dtype=torch.float32))[0]
        self.z.append(z)
        surprise = float("nan")
        if len(self.z) == self.K + 1 and len(self.a) == self.K:
            acts = torch.as_tensor(np.array(self.a), dtype=torch.float32).reshape(1, self.K * ACT_DIM)
            pred = self.policy.student.predictor(torch.cat([self.z[0][None], acts], dim=1))[0]
            surprise = float(1 - F.cosine_similarity(pred, z, dim=0))
        self.a.append(np.clip(np.asarray(action, dtype=np.float32), -1, 1))
        return surprise
