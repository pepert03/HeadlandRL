"""Experiment 32: where the episodes that start mid-manoeuvre come from, with and without the guide path.

  uv run python experiments/32_latent_no_guide/starts.py --n 300

Compares the starts halfway along the Hybrid A* guide path (the usual ones) with those obtained by driving at random
from the goal (`start_from_goal` in experiments/21_latent/train_latent.py). Description only; it trains nothing.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/21_latent"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_lat_mj_c6e.yaml")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--physics", default=None, help="defaults to the one in the configuration (mujoco)")
    ap.add_argument("--library", default=None)
    args = ap.parse_args()

    from train_latent import RepeatAction, start_from_goal
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.geometry import pose_errors

    cfg = load_config(str(ROOT / args.config))
    if args.library:
        cfg["scenario_library"] = args.library
    extra = {"physics": args.physics} if args.physics else {}
    env = RepeatAction(build_env(cfg, seed=0, **extra), 5)
    b = env.unwrapped
    b.set_curriculum(1.0, 1.0)
    rng = np.random.default_rng(0)

    def summary(name, rows, extra=""):
        f = np.array(rows)
        q = lambda v: "%.1f / %.1f / %.1f" % tuple(np.quantile(v, [0.1, 0.5, 0.9]))  # noqa: E731
        print(f"{name}: {len(f)} starts{extra}")
        print(f"  distance to the goal [m] (p10 / median / p90): {q(f[:, 0])}; as a fraction of the distance from the "
              f"real start: {q(f[:, 1])}")
        print(f"  heading error relative to the goal [degrees]: {q(f[:, 2])}")
        print(f"  inside a row (below the end of the rows): {100 * np.mean(f[:, 3]):.0f} %")

    def row(pose):
        d, dth = pose_errors(pose, b._goal)
        d0 = pose_errors(b._library.get(b._scenario_idx)[1], b._goal)[0]
        return d, d / d0, np.degrees(dth), float(pose[1] < 0.0)

    # the usual ones: a random point on the guide path
    b._frontier_p = 0.0
    guide = []
    for _ in range(args.n):
        env.reset()
        guide.append(row(b._state[:3]))
    summary("guide path", guide)

    # the new ones: driving at random from the goal
    b._frontier_p = 1.0
    meta, n_none, t0 = [], 0, time.time()
    for _ in range(args.n):
        sem = start_from_goal(env, rng)
        if sem is None:
            n_none += 1
            continue
        env.reset(options={"scenario": sem[0], "start": sem[1]})
        meta.append(row(b._state[:3]))
    seg = (time.time() - t0) / args.n
    summary("from the goal", meta, f" of {args.n} attempts ({n_none} did not move away from the goal); {seg * 1000:.0f} ms per attempt")


if __name__ == "__main__":
    main()
