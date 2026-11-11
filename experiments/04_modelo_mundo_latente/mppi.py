"""Planificacion MPPI en el espacio latente (sin politica).

Cada paso: N secuencias de T acciones alrededor del plan anterior desplazado;
coste = w_col * sum(riesgo) + w_pos * dpos_T + w_ang * dtheta_T + w_smooth * sum|da|;
media ponderada exp(-coste / temperatura); se ejecuta la primera accion.

Se examina como cualquier politica (obs del entorno de F_pert); es lento, conviene un subconjunto:
  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml \
      --model "mppi:runs/mundo/modelo.pt:n=256:T=20"
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from modelo import load  # noqa: E402


class MPPI:
    def __init__(self, env, model, n: int = 256, horizon: int = 20, sigma: float = 0.4, temp: float = 1.0,
                 w_col: float = 50.0, w_pos: float = 1.0, w_ang: float = 1.0, w_smooth: float = 0.1,
                 seed: int = 0):
        self.env, self.m, self.n, self.T, self.sigma, self.temp = env, model, n, horizon, sigma, temp
        self.w = (w_col, w_pos, w_ang, w_smooth)
        self.rng = np.random.default_rng(seed)
        self.plan = np.zeros((horizon, 2), np.float32)
        self.times: list[float] = []

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        if self.env.unwrapped._steps == 0:
            self.plan[:] = 0.0
            self.plan[:, 0] = 0.5  # empezar avanzando
        t0 = time.perf_counter()
        noise = self.rng.normal(0, self.sigma, (self.n, self.T, 2)).astype(np.float32)
        noise[0] = 0.0
        seq = np.clip(self.plan[None] + noise, -1, 1)
        s0 = self.m.enc(torch.as_tensor(obs[None], dtype=torch.float32)).expand(self.n, -1)
        risk, goal = self.m.imagine(s0, torch.as_tensor(seq))
        w_col, w_pos, w_ang, w_smooth = self.w
        cost = (w_col * risk.sum(1) + w_pos * goal[:, -1, 0] + w_ang * goal[:, -1, 1]).numpy()
        cost += w_smooth * np.abs(np.diff(seq, axis=1)).sum((1, 2))
        wts = np.exp(-(cost - cost.min()) / self.temp)
        wts /= wts.sum()
        best = (wts[:, None, None] * seq).sum(0)
        self.plan = np.concatenate([best[1:], best[-1:]]).astype(np.float32)
        self.times.append(time.perf_counter() - t0)
        return best[0]


def make_policy(env, spec: str) -> MPPI:
    """spec = '<modelo .pt>[:n=256][:T=20][:sigma=0.4][:temp=1][:w_col=50]'."""
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return MPPI(env, load(parts[0]), n=int(kw.get("n", 256)), horizon=int(kw.get("T", 20)),
                sigma=float(kw.get("sigma", 0.4)), temp=float(kw.get("temp", 1.0)),
                w_col=float(kw.get("w_col", 50.0)))
