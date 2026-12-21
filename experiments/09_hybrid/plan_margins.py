"""Plans with a safety margin for the training library (residual RL, experiment 09).

The library's guide path was planned without margin (it passes 4-8 cm from the rows); followed by
the classical tracker, it only completes 10 of 40 scenarios. In the exam the tracker plans with a margin
(0.20 m, then 0.10 m, then 0), so to train the residual with what it will see in the exam, those
plans are precomputed for each library scenario, from its start pose and with the true vehicle
(like the oracle).

  uv run python experiments/09_hybrid/plan_margins.py --library data/libraries/joint_v1.npz --workers 64
  -> data/libraries/joint_v1_plans.npz (poses, offsets, margin; offsets[i]==offsets[i+1] if there is no plan)
"""
from __future__ import annotations

import argparse
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from headland_rl.classical.hybrid_astar import plan  # noqa: E402
from headland_rl.envs.library import ScenarioLibrary  # noqa: E402

MARGINS, STEER_PEN, MAX_EXP = (0.20, 0.10, 0.0), 2.0, 200_000  # those of classical.PathTrackerPolicy
_LIB: dict = {}


def _init(path: str) -> None:
    _LIB["lib"] = ScenarioLibrary(path)


def _plan(i: int):
    p, start, _ = _LIB["lib"].get(i)
    for m in MARGINS:
        poses, _ = plan(p, start=np.asarray(start, float), max_exp=MAX_EXP, max_segments=5,
                        margin=m, steer_pen=STEER_PEN)
        if poses is not None and len(poses) > 1:
            return i, np.asarray(poses, np.float32), m
    return i, np.zeros((0, 3), np.float32), -1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", default="data/libraries/joint_v1.npz")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    lib = ScenarioLibrary(ROOT / args.library)
    n = len(lib) if args.limit is None else min(args.limit, len(lib))
    results: list = [None] * n
    with get_context("spawn").Pool(args.workers, initializer=_init, initargs=(str(ROOT / args.library),)) as pool:
        for k, (i, poses, m) in enumerate(pool.imap_unordered(_plan, range(n)), start=1):
            results[i] = (poses, m)
            if k % 100 == 0:
                print(f"  {k}/{n}", flush=True)
    offsets = np.cumsum([0] + [len(r[0]) for r in results])
    out = ROOT / args.library.replace(".npz", "_plans.npz")
    np.savez_compressed(out, poses=np.concatenate([r[0] for r in results]), offsets=offsets,
                        margin=np.array([r[1] for r in results], np.float32))
    ms = np.array([r[1] for r in results])
    print(f"-> {out}: margin 0.20 {np.mean(ms == 0.2):.0%}, 0.10 {np.mean(ms == 0.1):.0%}, "
          f"0 {np.mean(ms == 0.0):.0%}, no plan {np.mean(ms < 0):.0%}")


if __name__ == "__main__":
    main()
