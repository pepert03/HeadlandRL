"""Planificacion MPPI en el espacio latente (sin politica).

Cada paso: N secuencias de T acciones alrededor del plan anterior desplazado;
coste = w_col * sum(riesgo) + w_pos * dpos_T + w_ang * dtheta_T + w_smooth * sum|da|;
media ponderada exp(-coste / temperatura); se ejecuta la primera accion.

  uv run python experiments/04_modelo_mundo_latente/mppi.py --model experiments/04_modelo_mundo_latente/modelo.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from comun import ROOT, build_env, load_config, run, scenarios, wilson  # noqa: E402
from modelo import load  # noqa: E402


class MPPI:
    def __init__(self, model, n: int = 256, horizon: int = 20, sigma: float = 0.4, temp: float = 1.0,
                 w_col: float = 50.0, w_pos: float = 1.0, w_ang: float = 1.0, w_smooth: float = 0.1,
                 seed: int = 0):
        self.m, self.n, self.T, self.sigma, self.temp = model, n, horizon, sigma, temp
        self.w = (w_col, w_pos, w_ang, w_smooth)
        self.rng = np.random.default_rng(seed)
        self.plan = np.zeros((horizon, 2), np.float32)
        self.last_t = None

    def reset(self) -> None:
        self.plan[:] = 0.0

    @torch.no_grad()
    def __call__(self, obs: np.ndarray) -> np.ndarray:
        # nuevo episodio: el historial (ultimas 32*14 entradas) vuelve a ceros
        if not np.any(obs[-14:]):
            self.reset()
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
        self.last_t = time.perf_counter() - t0
        return best[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="configs/train_F.yaml")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_dynamics"])
    ap.add_argument("--limit", type=int, default=None, help="escenarios por regimen (es lento)")
    args = ap.parse_args()

    env = build_env(load_config(str(ROOT / args.config)))
    planner = MPPI(load(args.model), n=args.n, horizon=args.horizon)
    times = []
    for reg in args.regimes:
        res = []
        for s in scenarios([reg])[: args.limit]:
            planner.reset()
            res.append(run(env, planner, s))
            times.append(planner.last_t or 0.0)
        k = sum(r["success"] for r in res)
        lo, hi = wilson(k, len(res))
        print(f"MPPI {reg:15s} exito {k / len(res):.0%} [{lo:.0%}-{hi:.0%}] "
              f"choques {np.mean([r['collided'] for r in res]):.0%}", flush=True)
    print(f"tiempo de planificacion por paso: {1000 * np.mean(times):.1f} ms")


if __name__ == "__main__":
    main()
