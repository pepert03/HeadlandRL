"""Exams derived from an existing one: what the simulator held fixed, changed WITHOUT retraining anything.

Starts from an exam set (eval_set_v2 by default) and changes, in all its scenarios:
  --x-margin M     side walls M metres from the manoeuvre (the simulator puts them at 2 m)
  --width W        vehicle width [m] (always 1.23 in the exams)
  --overhang O     front and rear overhangs [m] (always 0.315)
  --v-scale K      maximum speed, forward and reverse, multiplied by K
  --end-angle A       oblique row end: the rows end staggered along a line at A degrees from the
                   perpendicular (A > 0: the target alley starts further ahead than the exit alley)
  --end-angle-max A   the same, with a different angle in each scenario, drawn between -A and +A (--seed)
  --edge-angle-max A    wedge-shaped headland (experiment 30): the outer headland edge is no longer parallel to the
                   row end and deviates from it by A/2 to A degrees, to one side or the other, drawn in each
                   scenario (CropParams.edge_angle_deg). At mid-manoeuvre the headland width is unchanged

By similarity, a vehicle K times larger in a vineyard K times larger and at the SAME speed is the same
problem as the original vehicle at 1/K of its speed (with K times more time): that is what --v-scale tests
(the exam is then run with a scaled --max-steps).

If the geometry changes (--relabel), Hybrid A* decides again which scenarios are feasible. Scenarios
in which the vehicle already starts in collision are discarded. Identifiers are kept, so each scenario
can be compared with the original.

  uv run python scripts/derive_exam.py --x-margin 6 --relabel --out data/eval/eval_set_v2_walls6.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_eval_set import _label  # noqa: E402

from headland_rl.envs.geometry import check_footprint_collision  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="data/eval/eval_set_v2.json")
    ap.add_argument("--x-margin", type=float, default=None)
    ap.add_argument("--width", type=float, default=None)
    ap.add_argument("--overhang", type=float, default=None)
    ap.add_argument("--v-scale", type=float, default=None)
    ap.add_argument("--end-angle", type=float, default=None,
                    help="oblique row end: angle [degrees] of the line where the rows end (needs --relabel)")
    ap.add_argument("--end-angle-max", type=float, default=None, help="angle drawn in each scenario between -A and +A")
    ap.add_argument("--edge-angle-max", type=float, default=None,
                    help="wedge-shaped headland: the outer edge deviates from the row end by A/2 to A degrees")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random draws (--end-angle-max, --edge-angle-max)")
    ap.add_argument("--relabel", action="store_true", help="relabel which scenarios are feasible (if the geometry changes)")
    ap.add_argument("--max-exp", type=int, default=150_000)
    ap.add_argument("--max-segments", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import numpy as np

    d = json.load(open(args.base, encoding="utf-8"))
    rng = np.random.default_rng([args.seed, 30])
    out, outside = [], 0
    for s in d["scenarios"]:
        s = json.loads(json.dumps(s))
        v, c = s["params"]["vehicle"], s["params"]["crop"]
        if args.x_margin is not None:
            c["x_margin"] = args.x_margin
        if args.width is not None:
            v["width"] = args.width
        if args.overhang is not None:
            v["front_overhang"] = v["rear_overhang"] = args.overhang
        if args.v_scale is not None:
            v["v_max"] *= args.v_scale
            v["v_rev_max"] *= args.v_scale
        if args.end_angle is not None:
            c["end_angle_deg"] = args.end_angle
        if args.end_angle_max is not None:
            c["end_angle_deg"] = round(float(rng.uniform(-args.end_angle_max, args.end_angle_max)), 3)
        if args.edge_angle_max is not None:
            deviation = float(rng.uniform(args.edge_angle_max / 2.0, args.edge_angle_max)) * (1 if rng.random() < 0.5 else -1)
            c["edge_angle_deg"] = round(c.get("end_angle_deg", 0.0) + deviation, 3)
        p = EpisodeParams(vehicle=VehicleParams(**v), crop=CropParams(**c))
        if check_footprint_collision(*s["start"], p)[0]:
            outside += 1
            continue
        out.append(s)
    print(f"{len(out)} scenarios; discarded for starting in collision: {outside}", flush=True)

    t0 = time.time()
    if args.relabel:
        tasks = [(k, s["params"], s["start"], args.max_exp, args.max_segments) for k, s in enumerate(out)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for n, (k, lab) in enumerate(ex.map(_label, tasks, chunksize=1), start=1):
                before = out[k]["feasible"]
                for field in ("ref_length_m", "ref_segments"):
                    out[k].pop(field, None)
                out[k].update(lab)
                out[k]["feasible_base"] = before
                if n % 50 == 0 or n == len(tasks):
                    print(f"  labelled {n}/{len(tasks)} ({time.time() - t0:.0f} s)", flush=True)
    meta = dict(d["meta"])
    meta.update(version=Path(args.out).stem, base=args.base,
                changes={k: v for k, v in (("x_margin", args.x_margin), ("width", args.width),
                                           ("overhang", args.overhang), ("v_scale", args.v_scale),
                                           ("end_angle", args.end_angle), ("end_angle_max", args.end_angle_max),
                                           ("edge_angle_max", args.edge_angle_max)) if v is not None},
                derived_seed=args.seed,
                relabel=args.relabel, discarded_start_collision=outside,
                n_feasible=sum(s["feasible"] for s in out),
                n_feasible_before=sum(s.get("feasible_base", s["feasible"]) for s in out))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "scenarios": out}, f, indent=1)
    print(f"-> {args.out}: {len(out)} scenarios, {meta['n_feasible']} feasible (before {meta['n_feasible_before']}) "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
