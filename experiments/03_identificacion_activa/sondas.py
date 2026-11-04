"""Sondas de identificabilidad: R^2 de cada parametro dinamico frente al tiempo.

Rasgos: latente z del codificador del alumno, o historial crudo aplanado.
Regresion ridge en forma cerrada, entrenada en el 70 % de los episodios y
evaluada en el resto, por tramos de tiempo dentro del episodio y alrededor de
eventos (primer cambio de marcha, primera saturacion de la direccion).

  uv run python experiments/03_identificacion_activa/sondas.py \
      --student runs/F/seed_0/student_best.pt --episodes 400
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from comun import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import BASE_DIM, PRIV_DIM, PRIV_NAMES, load_student  # noqa: E402

DYN = list(range(3, PRIV_DIM))  # L, delta_max, tau_v, tau_delta


def ridge(X: np.ndarray, y: np.ndarray, lam: float = 1e-2):
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xs = np.c_[(X - mu) / sd, np.ones(len(X))]
    w = np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ y)
    return lambda Z: np.c_[(Z - mu) / sd, np.ones(len(Z))] @ w


def r2(y, p) -> float:
    return float(1 - ((y - p) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="configs/train_F.yaml")
    ap.add_argument("--episodes", type=int, default=400)
    ap.add_argument("--bins", nargs="+", type=float, default=[0, 1, 2, 4, 8, 16, 50], help="segundos")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "resultados"))
    args = ap.parse_args()

    cfg = load_config(str(ROOT / args.config))
    env = build_env(cfg, seed=args.seed)
    policy = load_student(args.student)
    dt = env.unwrapped.dt
    feats_z, feats_h, ys, ts, eps, ev_gear, ev_sat = [], [], [], [], [], [], []
    for e in range(args.episodes):
        obs, _ = env.reset(seed=args.seed * 100_000 + e)
        t, t_gear, t_sat, done = 0, None, None, False
        while not done:
            _, mu, hist = policy.split(obs)
            with torch.no_grad():
                z = policy.student.encoder(torch.as_tensor(hist, dtype=torch.float32))[0].numpy()
            feats_z.append(z)
            feats_h.append(hist[0].ravel())
            ys.append(mu[0])
            ts.append(t * dt)
            eps.append(e)
            ev_gear.append(t_gear)
            ev_sat.append(t_sat)
            a = policy(obs)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            t += 1
            base = env.unwrapped
            if t_gear is None and info["gear_switches"] > 0:
                t_gear = t * dt
            if t_sat is None and abs(base._state[4]) > 0.95 * base.params.vehicle.delta_max:
                t_sat = t * dt
    Z, Hh, Y, T, E = map(np.array, (feats_z, feats_h, ys, ts, eps))
    G = np.array([np.nan if g is None else g for g in ev_gear])
    S = np.array([np.nan if s is None else s for s in ev_sat])
    train = E < int(0.7 * args.episodes)
    lines = ["| Parámetro | Rasgos | " + " | ".join(f"{a:g}–{b:g} s" for a, b in zip(args.bins[:-1], args.bins[1:]))
             + " | antes 1er cambio | después | antes saturación | después |",
             "|---|---|" + "---|" * (len(args.bins) + 3)]
    for j in DYN:
        for name, X in (("latente z", Z), ("historial", Hh)):
            f = ridge(X[train], Y[train, j])
            te = ~train
            p = f(X[te])
            cells = []
            for a, b in zip(args.bins[:-1], args.bins[1:]):
                m = (T[te] >= a) & (T[te] < b)
                cells.append(f"{r2(Y[te, j][m], p[m]):.2f}" if m.sum() > 20 else "-")
            for ev in (G, S):
                evt = ev[te]
                for m in ((np.isnan(evt) | (T[te] < evt)), (~np.isnan(evt) & (T[te] >= evt))):
                    cells.append(f"{r2(Y[te, j][m], p[m]):.2f}" if m.sum() > 20 else "-")
            lines.append(f"| {PRIV_NAMES[j]} | {name} | " + " | ".join(cells) + " |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sondas.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
