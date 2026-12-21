"""Experiment 37: annotates in an exam which feasible manoeuvres the bulb turn fits in and how long it would take.

For each feasible scenario it plans, like the training library (classical/bulb_turn.py), the path of up to 5
segments and a forward-only one, and stores in the scenario itself:
  bulb        true if the bulb turn fits (there is a forward-only path) and the Hybrid A* one has reversing
  t_reverse  estimated time of the path with reversing [s] (if it has one)
  t_bulb      estimated time of the bulb turn [s] (if it exists)
Nothing else in the exam changes: the scenarios, their feasibility labels and their identifiers are the same.

  uv run python experiments/archive/37_bulb_turn/annotate.py --exam data/eval/dev_set_v2_walls6.json --workers 64
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from headland_rl.classical.bulb_turn import plan_with_bulb  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402


def _one(task: tuple[int, dict, list[float], int]) -> tuple[int, dict]:
    i, params, start, max_exp = task
    p = EpisodeParams(vehicle=VehicleParams(**params["vehicle"]), crop=CropParams(**params["crop"]))
    _, _, info = plan_with_bulb(p, np.array(start), max_exp, 5, "always")
    return i, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", required=True, help="rewritten in the same file")
    ap.add_argument("--max-exp", type=int, default=150_000)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    path = Path(args.exam)
    d = json.loads(path.read_text(encoding="utf-8"))
    tasks = [(k, s["params"], s["start"], args.max_exp) for k, s in enumerate(d["scenarios"]) if s["feasible"]]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, info in ex.map(_one, tasks, chunksize=1):
            d["scenarios"][k].update(info)
    n = sum(bool(s.get("bulb")) for s in d["scenarios"])
    d["meta"]["bulb"] = {"n": n, "n_feasible": len(tasks), "seconds": round(time.time() - t0)}
    path.write_text(json.dumps(d), encoding="utf-8")
    print(f"{path}: the bulb turn fits in {n} of {len(tasks)} feasible manoeuvres ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
