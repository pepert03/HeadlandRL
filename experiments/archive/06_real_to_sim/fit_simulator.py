"""Fitting the simulator to real logs by multiple shooting + CEM.

Fitted parameters (with physical bounds): L, delta_max_deg, tau_v, tau_delta,
gear_switch_time and the unmodelled dynamics (slip_long, understeer,
backlash_deg, deadband_mps, lag_speed_gain, delay_steps).

  uv run python experiments/archive/06_real_to_sim/fit_simulator.py \
      --real experiments/archive/05_real_data_pretraining/real.npz --iters 30 --pop 64
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # experiments/ (common.py)

import numpy as np  # noqa: E402

import common  # noqa: E402,F401
from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG, HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.unmodeled import UnmodeledDynamics  # noqa: E402

# name, minimum, maximum, nominal (Twizy)
SPACE = [
    ("L", 1.4, 2.0, 1.69), ("delta_max_deg", 15.0, 40.0, 26.0), ("tau_v", 0.05, 1.5, 0.3),
    ("tau_delta", 0.05, 1.5, 0.5), ("gear_switch_time", 0.0, 3.0, 1.0),
    ("slip_long", 0.0, 0.5, 0.0), ("understeer", 0.0, 0.5, 0.0), ("backlash_deg", 0.0, 6.0, 0.0),
    ("deadband_mps", 0.0, 0.2, 0.0), ("lag_speed_gain", 0.0, 2.0, 0.0), ("delay_steps", 0.0, 5.0, 0.0),
]
VEH = {"L", "delta_max_deg", "tau_v", "tau_delta", "gear_switch_time"}
LO = np.array([s[1] for s in SPACE])
HI = np.array([s[2] for s in SPACE])
NOMINAL = np.array([s[3] for s in SPACE])
# "infinite" vineyard: the fit must not end because of collisions
OPEN_FIELD = CropParams(headland_width=1e4, crop_depth=1e4, x_margin=1e4, row_spacing=1e3, row_width=0.0)


def to_params(theta: np.ndarray) -> tuple[VehicleParams, UnmodeledDynamics]:
    kv, ku = {}, {}
    for (name, *_), v in zip(SPACE, theta):
        (kv if name in VEH else ku)[name] = float(v)
    ku["delay_steps"] = int(round(ku["delay_steps"]))
    return VehicleParams(**kv), UnmodeledDynamics(**ku)


def windows(rows: np.ndarray, lengths: np.ndarray, win: int, stride: int) -> list[np.ndarray]:
    out, b = [], np.r_[0, np.cumsum(lengths)]
    for a, z in zip(b[:-1], b[1:]):
        for i in range(a, z - win, stride):
            out.append(rows[i:i + win + 1])
    return out


def simulate_window(env: HeadlandTurnEnv, w: np.ndarray, veh: VehicleParams, un: UnmodeledDynamics):
    """Mean position [m] and heading [rad] error in open loop from the real state."""
    x, y, c, s, v, delta = w[0, :6]
    env.reset(options={"params": EpisodeParams(vehicle=veh, crop=OPEN_FIELD), "start": [x, y, math.atan2(s, c)],
                       "unmodeled": un})
    env._state[3], env._state[4] = v, delta
    env._gear = int(np.sign(w[0, 10])) or 1
    d_abs = math.radians(DEFAULT_DELTA_ABS_DEG)
    e_pos, eth = 0.0, 0.0
    for k in range(len(w) - 1):
        a0, a1 = w[k, 12], w[k, 13]
        cmd = np.array([a0 * (veh.v_max if a0 >= 0 else veh.v_rev_max), a1 * d_abs])
        env.step(cmd)
        sx, sy, sth = env._state[:3]
        rx, ry = w[k + 1, 0], w[k + 1, 1]
        rth = math.atan2(w[k + 1, 3], w[k + 1, 2])
        e_pos += math.hypot(sx - rx, sy - ry)
        eth += abs(math.atan2(math.sin(sth - rth), math.cos(sth - rth)))
    n = len(w) - 1
    return e_pos / n, eth / n


def loss(env, wins, theta, w_ang: float) -> float:
    veh, un = to_params(theta)
    errs = [simulate_window(env, w, veh, un) for w in wins]
    return float(np.mean([p + w_ang * a for p, a in errs]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--window", type=float, default=5.0, help="seconds per shooting window")
    ap.add_argument("--max-windows", type=int, default=300)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--pop", type=int, default=64)
    ap.add_argument("--elite", type=float, default=0.15)
    ap.add_argument("--w-ang", type=float, default=1.0, help="equivalent metres per radian")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    d = np.load(args.real)
    win = int(args.window / args.dt)
    wins = windows(d["rows"], d["lengths"], win, win // 2)
    if len(wins) > args.max_windows:
        wins = [wins[i] for i in rng.choice(len(wins), args.max_windows, replace=False)]
    env = HeadlandTurnEnv(dt=args.dt, max_steps=10**9)
    print(f"{len(wins)} windows of {args.window:g} s", flush=True)

    mean = NOMINAL.copy()
    std = (HI - LO) / 4
    n_el = max(2, int(args.pop * args.elite))
    hist, best, best_l = [], NOMINAL.copy(), loss(env, wins, NOMINAL, args.w_ang)
    nominal_l = best_l
    print(f"nominal: {nominal_l:.4f}", flush=True)
    for it in range(args.iters):
        pop = np.clip(mean + std * rng.standard_normal((args.pop, len(SPACE))), LO, HI)
        pop[0] = best
        ls = np.array([loss(env, wins, th, args.w_ang) for th in pop])
        elite = pop[np.argsort(ls)[:n_el]]
        mean, std = elite.mean(0), elite.std(0) + 1e-3 * (HI - LO)
        if ls.min() < best_l:
            best_l, best = float(ls.min()), pop[int(np.argmin(ls))].copy()
        hist.append({"iter": it, "best": best_l, "elite_mean_loss": float(np.sort(ls)[:n_el].mean())})
        print(f"it {it}: best {best_l:.4f}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [s[0] for s in SPACE]
    (out / "fit.json").write_text(json.dumps({
        "best": dict(zip(names, best.tolist())), "elite_mean": dict(zip(names, mean.tolist())),
        "elite_std": dict(zip(names, std.tolist())), "loss_nominal": nominal_l, "loss_best": best_l,
        "history": hist, "args": vars(args)}, indent=1))
    lines = ["# Suggested ranges (elite mean +- 2 standard deviations, clipped)"]
    for n_, m, s, lo, hi in zip(names, mean, std, LO, HI):
        lines.append(f"{n_}: [{max(lo, m - 2 * s):.3f}, {min(hi, m + 2 * s):.3f}]")
    (out / "suggested_ranges.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    vb, ub = to_params(best)
    vn, un = to_params(NOMINAL)
    errors = [simulate_window(env, w, vn, un) for w in wins], [simulate_window(env, w, vb, ub) for w in wins]
    md = ["| Parameters | Position error [m] | Heading error [°] |", "|---|---|---|"]
    for name, r in zip(("Twizy nominal", "fitted"), errors):
        md.append(f"| {name} | {np.mean([a for a, _ in r]):.3f} | {math.degrees(np.mean([b for _, b in r])):.2f} |")
    (out / "residuals.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
