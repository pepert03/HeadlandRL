"""Real logs (CSV) -> episodes of rows (base obs 12 + action 2) as in the simulator.

Per run: resampling to dt, cutting into segments of `--segment` seconds (or at
data gaps), local frame with the segment start at (0,0) facing +y, hindsight
goal = final pose of the segment, action normalised like the policy's
([-1,1]: v/v_max or v/v_rev, delta/35 deg).

  uv run python experiments/archive/05_real_data_pretraining/convert_logs.py \
      --csv logs/*.csv --out experiments/archive/05_real_data_pretraining/real.npz
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # experiments/ (common.py)

import numpy as np  # noqa: E402

import common  # noqa: E402,F401
from headland_rl.adaptation import BASE_DIM, ROW_DIM  # noqa: E402
from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG  # noqa: E402
from headland_rl.envs.params import VehicleParams  # noqa: E402

COLS = ["t", "x", "y", "yaw", "v", "delta", "v_cmd", "delta_cmd", "gear"]


def read(path: str) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for c in COLS:
        if rows and c in rows[0]:
            out[c] = np.array([float(r[c]) if r[c] != "" else np.nan for r in rows])
    return out


def complete(d: dict, L: float) -> dict:
    """Fills in delta and gear if they are missing."""
    if "delta" not in d:
        yaw_rate = np.gradient(np.unwrap(d["yaw"]), d["t"])
        v = np.where(np.abs(d["v"]) < 0.05, np.nan, d["v"])
        d["delta"] = np.nan_to_num(np.arctan(yaw_rate * L / v))
    if "gear" not in d:
        g = np.sign(d["v"])
        g[g == 0] = np.nan
        # keeps the last known gear while stationary
        last = 1.0
        for i in range(len(g)):
            last = g[i] if not np.isnan(g[i]) else last
            g[i] = last
        d["gear"] = g
    return d


def resample(d: dict, dt: float) -> dict:
    t = np.arange(d["t"][0], d["t"][-1], dt)
    out = {"t": t}
    for k, v in d.items():
        if k == "t":
            continue
        if k == "yaw":
            out[k] = np.interp(t, d["t"], np.unwrap(v))
        elif k == "gear":
            out[k] = v[np.searchsorted(d["t"], t, side="right") - 1]
        else:
            out[k] = np.interp(t, d["t"], v)
    return out


def rows_of_segment(d: dict, i0: int, i1: int, veh: VehicleParams) -> np.ndarray:
    x0, y0, yaw0 = d["x"][i0], d["y"][i0], d["yaw"][i0]
    rot = math.pi / 2 - yaw0  # the segment starts facing +y
    c, s = math.cos(rot), math.sin(rot)
    px, py = d["x"][i0:i1] - x0, d["y"][i0:i1] - y0
    x, y = c * px - s * py, s * px + c * py
    th = d["yaw"][i0:i1] + rot
    gx, gy, gth = x[-1], y[-1], th[-1]
    v, delta = d["v"][i0:i1], d["delta"][i0:i1]
    dth = np.arctan2(np.sin(gth - th), np.cos(gth - th))
    base = np.column_stack([x, y, np.cos(th), np.sin(th), v, delta, gx - x, gy - y,
                            np.cos(dth), np.sin(dth), d["gear"][i0:i1], np.zeros_like(x)])
    vc = d["v_cmd"][i0:i1]
    a0 = np.where(vc >= 0, vc / veh.v_max, vc / veh.v_rev_max)
    a1 = d["delta_cmd"][i0:i1] / math.radians(DEFAULT_DELTA_ABS_DEG)
    act = np.clip(np.column_stack([a0, a1]), -1, 1)
    assert base.shape[1] == BASE_DIM
    return np.concatenate([base, act], axis=1).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--dt", type=float, default=0.1)
    ap.add_argument("--segment", type=float, default=50.0, help="seconds per segment")
    ap.add_argument("--max-gap", type=float, default=0.5, help="gap [s] that cuts a segment")
    ap.add_argument("--out", default=str(HERE / "real.npz"))
    args = ap.parse_args()

    veh = VehicleParams()
    episodes = []
    files = [f for pat in args.csv for f in glob.glob(pat)]
    for path in files:
        d = complete(read(path), veh.L)
        gaps = np.flatnonzero(np.diff(d["t"]) > args.max_gap)
        bounds = np.r_[0, gaps + 1, len(d["t"])]
        for a, b in zip(bounds[:-1], bounds[1:]):
            if d["t"][b - 1] - d["t"][a] < 5.0:
                continue
            r = resample({k: v[a:b] for k, v in d.items()}, args.dt)
            n = int(args.segment / args.dt)
            for i0 in range(0, len(r["t"]) - 50, n):
                episodes.append(rows_of_segment(r, i0, min(i0 + n, len(r["t"])), veh))
    lens = np.array([len(e) for e in episodes])
    np.savez_compressed(args.out, rows=np.concatenate(episodes) if episodes else np.zeros((0, ROW_DIM)),
                        lengths=lens)
    print(f"-> {args.out}: {len(files)} files, {len(episodes)} segments, {lens.sum() * args.dt / 3600:.2f} h")


if __name__ == "__main__":
    main()
