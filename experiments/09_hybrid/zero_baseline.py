"""Residual RL diagnosis: success of the base command (zero correction) in the training environment.

Compares, on the same library scenarios, the classical method that replans with Hybrid A* (as in the
exam) with the residual's tracker, which follows the precomputed plan and only re-projects onto it.

  uv run python experiments/09_hybrid/zero_baseline.py --mode guide --level 0.5 -n 40
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(HERE.parent / "07_benchmark"), str(HERE)]

import classical  # noqa: E402
from headland_rl.config import build_env, load_config  # noqa: E402
from residual import GuideTracker  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["astar", "guide", "guide_astar"], required=True)
    ap.add_argument("--level", type=float, default=0.5)
    ap.add_argument("-n", type=int, default=40)
    a = ap.parse_args()
    cfg = copy.deepcopy(load_config(str(ROOT / "configs/train_E_res.yaml")))
    res_cfg = cfg.pop("residual")
    cfg["unmodeled_level"] = a.level
    d = np.load(ROOT / res_cfg["plans"])
    poses, offsets = d["poses"].astype(float), d["offsets"]
    env = build_env(cfg, 10_000)
    if a.mode == "astar":
        pol = classical.make_policy(env, vehicle="real")
    else:
        pol = GuideTracker(env, vehicle="real", replan_astar=a.mode == "guide_astar")
    ok, why = [], {}
    for _ in range(a.n):
        obs, _ = env.reset()
        i = env.unwrapped._scenario_idx
        if a.mode.startswith("guide"):
            pol.path = poses[offsets[i]:offsets[i + 1]] if offsets[i + 1] - offsets[i] > 1 else None
            pol.max_replans = 3
        pol.segs = None
        done = False
        while not done:
            obs, _, t, tr, info = env.step(pol(obs))
            done = t or tr
        s = int(info["success"] and not info["collided"])
        ok.append(s)
        k = "success" if s else (info["collision_reason"] or ("timeout" if info["timeout"] else "otro"))
        why[k] = why.get(k, 0) + 1
        print(f"  {i} {k}", flush=True)
    print(f"{a.mode} level {a.level}: success {np.mean(ok):.0%} (n={a.n}) {why}", flush=True)


if __name__ == "__main__":
    main()
