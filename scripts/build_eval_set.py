"""Builds the fixed set of exam scenarios (the 5 regimes of the protocol).

Each scenario stores the crop and vehicle parameters, the start pose (with its
noise already sampled) and whether it is feasible according to the Hybrid A*
planner. All conditions (A-F and the classical baseline) are examined on this
same file, so differences are due to the method and not to chance.

Scenarios in which the vehicle already starts in collision are discarded (and
counted): with narrow alleys the Twizy footprint does not fit in the alley.

Feasible = the planner finds a manoeuvre of at most `--max-segments` segments
(5 by default, decision v0). Without a limit almost everything is feasible by
shuttling back and forth (10 segments with a 1.5 m headland), which is not
acceptable for an agricultural vehicle.

Usage:
  uv run python scripts/build_eval_set.py                       # -> data/eval/eval_set_v1.json
  uv run python scripts/build_eval_set.py --n 10 --n-edge 6 --out data/eval/mini.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from headland_rl.classical.hybrid_astar import count_segments, plan
from headland_rl.envs.geometry import check_footprint_collision, start_pose
from headland_rl.envs.params import (
    CropParams,
    DomainRanges,
    EpisodeParams,
    InitNoise,
    VehicleParams,
)
from headland_rl.envs.randomization import EvalRegime, sample_eval_params


def _label(task: tuple[int, dict, list[float], int, int]) -> tuple[int, dict]:
    """Feasibility label of a scenario (runs in a separate process)."""
    i, params, start, max_exp, max_segments = task
    p = EpisodeParams(vehicle=VehicleParams(**params["vehicle"]), crop=CropParams(**params["crop"]))
    t0 = time.perf_counter()
    poses, n = plan(p, start=np.array(start), max_exp=max_exp, max_segments=max_segments)
    out = {
        "feasible": poses is not None,
        # exhausting the budget without closing the search is not a proof of infeasibility
        "label_exhaustive": poses is not None or n < max_exp,
        "planner_expansions": n,
        "planner_seconds": round(time.perf_counter() - t0, 1),
    }
    if poses is not None:
        out["ref_length_m"] = round(len(poses) * 0.1, 2)
        out["ref_segments"] = count_segments(poses)
    return i, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60, help="scenarios per ID/OOD regime")
    ap.add_argument("--n-edge", type=int, default=40, help="feasibility-edge scenarios")
    ap.add_argument("--n-nominal", type=int, default=20, help="nominal diagnostic scenarios")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-exp", type=int, default=150_000, help="planner budget (expansions)")
    ap.add_argument("--max-segments", type=int, default=5,
                    help="maximum segments of an acceptable manoeuvre (decision v0)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mirror-frac", type=float, default=0.0,
                    help="fraction of scenarios with a left turn (field `mirror`; 0 = as in eval_set_v1)")
    ap.add_argument("--out", default="data/eval/eval_set_v1.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    # separate RNG for the turn side: it does not alter the scenario sampling
    rng_m = np.random.default_rng(args.seed + 10_000)
    fixed_v, fixed_c, ranges, noise = VehicleParams(), CropParams(), DomainRanges(), InitNoise()
    scenarios, rejected = [], {}
    for regime in EvalRegime:
        n_target = {EvalRegime.FEASIBILITY_EDGE: args.n_edge,
                    EvalRegime.NOMINAL: args.n_nominal}.get(regime, args.n)
        rejected[regime.value] = 0
        while sum(s["regime"] == regime.value for s in scenarios) < n_target:
            p = sample_eval_params(regime, rng, fixed_v, fixed_c, ranges)
            s0 = start_pose(p) + np.array([
                rng.normal(0, noise.x_std),
                rng.normal(0, noise.y_std),
                math.radians(rng.normal(0, noise.theta_std_deg)),
            ])
            if check_footprint_collision(*s0, p)[0]:
                rejected[regime.value] += 1
                continue
            scenarios.append({
                "id": len(scenarios),
                "regime": regime.value,
                "params": {"vehicle": asdict(p.vehicle), "crop": asdict(p.crop)},
                "start": [float(v) for v in s0],
                "r_min": round(p.vehicle.r_min, 3),
                "feasibility_margin": round(p.crop.headland_width / (2 * p.vehicle.r_min), 3),
                # left turn: the real world is the mirror image (x -> -x) of this scenario
                "mirror": bool(rng_m.random() < args.mirror_frac),
            })

    print(f"{len(scenarios)} scenarios; discarded for starting in collision: {rejected}")
    t0 = time.time()
    tasks = [(s["id"], s["params"], s["start"], args.max_exp, args.max_segments) for s in scenarios]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (i, lab) in enumerate(ex.map(_label, tasks, chunksize=1), start=1):
            scenarios[i].update(lab)
            if k % 20 == 0 or k == len(tasks):
                print(f"  labelled {k}/{len(tasks)} ({time.time() - t0:.0f} s)")

    summary = {}
    for regime in EvalRegime:
        subset = [s for s in scenarios if s["regime"] == regime.value]
        summary[regime.value] = {
            "n": len(subset),
            "feasible": sum(s["feasible"] for s in subset),
            "infeasible_exhaustive": sum((not s["feasible"]) and s["label_exhaustive"] for s in subset),
            "rejected_start_collision": rejected[regime.value],
        }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": out.stem, "seed": args.seed, "max_exp": args.max_exp,
        "max_segments": args.max_segments, "mirror_frac": args.mirror_frac,
        "init_noise": asdict(noise), "summary": summary,
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "scenarios": scenarios}, f, indent=1)
    print(json.dumps(summary, indent=1))
    print(f"-> {out} ({time.time() - t0:.0f} s labelling)")


if __name__ == "__main__":
    main()
