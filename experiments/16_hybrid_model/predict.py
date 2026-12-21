"""How the learned basis predicts what it has NOT seen: the exam's reserved dynamics (experiment 16, part B).

  uv run python experiments/16_hybrid_model/predict.py --base runs/modelo16/base.npz [--level 2.0]

Drives vehicles with the reserved dynamics (never used for training) and, after seeing n steps of each one,
measures the error when predicting the residual of each of the next 40 steps: without correction, with today's
correction (the 7 hand-written functions) and with the learned basis. Also what fraction of the steps falls within
the 90 % interval each one gives. It uses no scenario from the exam or the development set: it generates its own.
"""
from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import REGIMES, Base  # noqa: E402
from family import ReservedEffects, generate  # noqa: E402

NAME = {"v": "Speed response (m/s)", "d": "Steering response (rad)",
          "pos": "Displacement (m)", "heading": "Yaw (rad)"}
N_TARGET = 40


def evaluate(base: Base, d: dict, n: int) -> dict:
    """{regression: (root-mean-square error, 90 % coverage)} predicting the OBJ steps after the n seen."""
    se = {r: 0.0 for r in REGIMES}
    inside = {r: 0.0 for r in REGIMES}
    count = {r: 0 for r in REGIMES}
    for za, zk, Y, M in zip(d["za"], d["zk"], d["Y"], d["M"]):
        ok = np.flatnonzero(M)
        if len(ok) < n + N_TARGET:
            continue
        c, o = ok[:n], ok[n:n + N_TARGET]
        post = base.posterior(za[c].astype(float), zk[c].astype(float), Y[c].astype(float)) if n else \
            base.posterior(None, None, None)
        lon, lat, yaw = base.f_kin(zk[o].astype(float))
        fa = base.f_act(za[o].astype(float))
        rows = {"pos": (np.concatenate([lon, lat]), np.concatenate([Y[o, 2], Y[o, 3]])), "heading": (yaw, Y[o, 4]),
                 "v": (fa, Y[o, 0]), "d": (fa, Y[o, 1])}
        for r in REGIMES:
            X, y = rows[r]
            w, A = post[r]
            if len(w):
                mu = X @ w
                var = base.sigma[r] ** 2 + (X * np.linalg.solve(A, X.T).T).sum(1)
            else:
                mu, var = np.zeros(len(y)), np.full(len(y), base.sigma[r] ** 2)
            se[r] += float(((y - mu) ** 2).sum())
            inside[r] += float((np.abs(y - mu) < 1.645 * np.sqrt(var)).sum())
            count[r] += len(y)
    return {r: (np.sqrt(se[r] / max(count[r], 1)), inside[r] / max(count[r], 1)) for r in REGIMES}


def main() -> None:
    from stable_baselines3 import PPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/modelo16/base.npz")
    ap.add_argument("--level", type=float, default=2.0)
    ap.add_argument("--scenarios", type=int, default=60)
    ap.add_argument("--copies", type=int, default=32)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--policies", default="runs/E_pert/seed_{k}/best_model.zip")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    models = [PPO.load(ROOT / args.policies.format(k=k), device="cpu") for k in range(10)
               if (ROOT / args.policies.format(k=k)).exists()]
    d = generate(args.scenarios, args.copies, 250, args.seed, models,
                hook=functools.partial(ReservedEffects, level=args.level))
    dt, vn = 0.1, 0.83
    today, base = Base.hand_only(dt, vn), Base.load(ROOT / args.base, dt, vn)
    nothing = Base(dt, vn, None)
    nothing.prior = {"pos": np.full(4, 1e30), "heading": np.full(3, 1e30), "v": np.zeros(0), "d": np.zeros(0)}
    print(f"Reserved dynamics ×{args.level:g}: {len(d['M'])} vehicles, {int(d['M'].sum())} steps. Error when predicting the "
          f"one-step residual (root-mean-square error; in brackets, steps within the 90 % interval)\n")
    print("| Steps seen | Residual | No correction | Today's correction | Learned basis |")
    print("|---|---|---|---|---|")
    for n in (0, 20, 80):
        e0, e1, e2 = evaluate(nothing, d, n), evaluate(today, d, n), evaluate(base, d, n)
        for r in ("pos", "heading", "v", "d"):
            print(f"| {n} | {NAME[r]} | {e0[r][0]:.3g} | {e1[r][0]:.3g} ({100 * e1[r][1]:.0f} %) | "
                  f"{e2[r][0]:.3g} ({100 * e2[r][1]:.0f} %) |")


if __name__ == "__main__":
    main()
