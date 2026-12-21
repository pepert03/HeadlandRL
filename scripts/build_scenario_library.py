"""Library of training scenarios with their guide path (steps B-F).

Backplay needs a planner reference for each scenario, and planning in every
episode is impractical (0.2-40 s per scenario). A library is precomputed:
scenarios sampled with the condition's randomisation mode
(geometry / dynamics / joint), their noisy start pose and the Hybrid A*
manoeuvre (at most `--max-segments` segments). The environment picks a
scenario from the library in each episode.

Only feasible scenarios are kept (no reference means no backplay) and those
that start in collision are discarded; both are counted. The seed differs
from that of the exam set so that they share no scenarios.

With `--end-angle-max A` the row end is oblique (experiment 13): each scenario's angle is drawn between
-A and +A degrees (CropParams.end_angle_deg) and the guide path is planned with staggered rows.

Experiment 28: `--hard-corner` samples the hard corner of the training ranges (narrow headland, long vehicle
with little steering: the sampling of the exam's `feasibility_edge` family, with another seed) and `--keep-infeasible`
also keeps scenarios with no known manoeuvre, with an empty guide path and "feasible": false. `--merge A B`
merges two existing libraries into `--out`.

Experiment 37: `--x-margin M` puts the side walls M metres away (2 by default) and `--bulb rapida` uses the
bulb turn (forward only) as the guide path when it is quicker to drive than the reversing one; `--bulb always`
uses it whenever the bulb fits (classical/bulb_turn.py). `--bulb-only` samples only vineyards where the bulb can
fit (target alley less than two turning radii away and a headland of at least two radii plus 1 m) and keeps only
scenarios whose guide path is a bulb turn (experiment 37, third version).

Usage:
  uv run python scripts/build_scenario_library.py --mode geometry --n 2000
  -> data/libraries/geometry_v1.npz
  uv run python scripts/build_scenario_library.py --mode joint --n 3000 --seed 3 --end-angle-max 35 \
      --out data/libraries/joint_obl_v1.npz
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

from headland_rl.classical.bulb_turn import plan_with_bulb
from headland_rl.classical.hybrid_astar import count_segments, plan
from headland_rl.envs.geometry import check_footprint_collision, start_pose
from headland_rl.envs.params import (
    CropParams,
    DomainRanges,
    EpisodeParams,
    InitNoise,
    VehicleParams,
)
from headland_rl.envs.randomization import DRMode, EvalRegime, sample_episode_params, sample_eval_params


def _plan(task: tuple[int, dict, list[float], int, int, str | None]):
    i, params, start, max_exp, max_segments, bulb = task
    p = EpisodeParams(vehicle=VehicleParams(**params["vehicle"]), crop=CropParams(**params["crop"]))
    if bulb:
        poses, n, info = plan_with_bulb(p, np.array(start), max_exp, max_segments, bulb)
        return i, poses, n, info
    poses, n = plan(p, start=np.array(start), max_exp=max_exp, max_segments=max_segments)
    return i, poses, n, {}


def merge_libraries(paths: list[str], out: str) -> None:
    """Merges two libraries (scenarios and guide paths, in order)."""
    ds = [np.load(r) for r in paths]
    scenario = [s for d in ds for s in json.loads(str(d["scenarios"]))]
    lens = np.concatenate([np.diff(d["offsets"]) for d in ds])
    meta = {"merged": paths, "parts": [json.loads(str(d["meta"])) for d in ds], "n_kept": len(scenario),
            "n_without_path": int((lens == 0).sum())}
    np.savez_compressed(out, poses=np.concatenate([d["poses"] for d in ds]),
                        offsets=np.concatenate([[0], np.cumsum(lens)]), scenarios=np.array(json.dumps(scenario)),
                        meta=np.array(json.dumps(meta)))
    print(json.dumps({k: v for k, v in meta.items() if k != "parts"}), "->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["geometry", "dynamics", "joint"], default="joint")
    ap.add_argument("--n", type=int, default=2000, help="scenarios to sample (before filtering)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-exp", type=int, default=150_000)
    ap.add_argument("--max-segments", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--end-angle-max", type=float, default=0.0,
                    help="oblique row end: the angle is drawn between -A and +A degrees (0 = perpendicular)")
    ap.add_argument("--min-segments", type=int, default=0,
                    help="keep only scenarios whose reference has at least this many segments (experiment 17: "
                         "library of long manoeuvres)")
    ap.add_argument("--lanes-max", type=int, default=0,
                    help="if > 0, alleys skipped between 1 and this number (experiment 23; default 1-4)")
    ap.add_argument("--hard-corner", action="store_true",
                    help="sample the hard corner of the training ranges (experiment 28)")
    ap.add_argument("--keep-infeasible", action="store_true",
                    help="also keep scenarios with no known manoeuvre, without a guide path (experiment 28)")
    ap.add_argument("--x-margin", type=float, default=None,
                    help="side walls this many metres from the manoeuvre (experiment 37; default 2)")
    ap.add_argument("--bulb", choices=["rapida", "always"], default=None,
                    help="bulb-turn guide path when it is quicker to drive than the reversing one (rapida) or whenever "
                         "it fits (always) (experiment 37)")
    ap.add_argument("--bulb-only", action="store_true",
                    help="only vineyards where the bulb turn can fit, and keep only bulb turns (with --bulb)")
    ap.add_argument("--merge", nargs=2, default=None, help="merge two existing libraries into --out")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.merge:
        merge_libraries(args.merge, args.out)
        return
    rng = np.random.default_rng(args.seed)
    fixed_v, fixed_c, ranges, noise = VehicleParams(), CropParams(), DomainRanges(), InitNoise()
    if args.end_angle_max > 0:
        ranges.end_angle_deg = (-args.end_angle_max, args.end_angle_max)
    if args.lanes_max > 0:
        ranges.n_lanes = (1, args.lanes_max)
    if args.x_margin is not None:
        fixed_c.x_margin = args.x_margin
    candidates, rejected = [], 0
    while len(candidates) < args.n:
        if args.hard_corner:
            p = sample_eval_params(EvalRegime.FEASIBILITY_EDGE, rng, fixed_v, fixed_c, ranges)
        else:
            p = sample_episode_params(DRMode(args.mode), rng, fixed_v, fixed_c, ranges)
        if args.bulb_only:
            r = p.vehicle.r_min
            if not (p.crop.n_lanes * p.crop.row_spacing < 2 * r and p.crop.headland_width >= 2 * r + 1.0):
                continue
        s0 = start_pose(p)
        if args.mode in ("geometry", "joint"):
            # the start offset is part of the geometric variation (step B), not of
            # the vehicle variation: in C the start pose is the nominal one, as in the environment
            s0 = s0 + np.array([
                rng.normal(0, noise.x_std),
                rng.normal(0, noise.y_std),
                math.radians(rng.normal(0, noise.theta_std_deg)),
            ])
        if check_footprint_collision(*s0, p)[0]:
            rejected += 1
            continue
        candidates.append({"params": {"vehicle": asdict(p.vehicle), "crop": asdict(p.crop)},
                      "start": [float(v) for v in s0]})
    print(f"{len(candidates)} candidates; discarded for starting in collision: {rejected}", flush=True)

    t0 = time.time()
    refs: dict[int, np.ndarray] = {}
    bulb_info: dict[int, dict] = {}
    infeasible = 0
    tasks = [(i, c["params"], c["start"], args.max_exp, args.max_segments, args.bulb)
             for i, c in enumerate(candidates)]
    # In blocks saved to disk: if interrupted, relaunching with the same arguments
    # skips the blocks already planned (sampling is deterministic).
    out = Path(args.out or f"data/libraries/{args.mode}_v1.npz")
    cache = out.parent / f"{out.stem}_blocks"
    cache.mkdir(parents=True, exist_ok=True)
    block = 200
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for b0 in range(0, len(tasks), block):
            fb = cache / f"block_{b0:05d}.npz"
            if not fb.exists():
                results = list(ex.map(_plan, tasks[b0:b0 + block], chunksize=1))
                ids = np.array([i for i, poses, _, _ in results if poses is not None], dtype=int)
                lens = np.array([len(poses) for _, poses, _, _ in results if poses is not None], dtype=int)
                cat = [poses.astype(np.float32) for _, poses, _, _ in results if poses is not None]
                info = {int(i): inf for i, poses, _, inf in results if poses is not None and inf}
                np.savez(cache / "tmp.npz", ids=ids, lens=lens,
                         poses=np.concatenate(cat) if cat else np.zeros((0, 3), np.float32),
                         n=np.array(len(results)), info=np.array(json.dumps(info)))
                (cache / "tmp.npz").replace(fb)
            d = np.load(fb)
            for i, a in zip(d["ids"], np.split(d["poses"], np.cumsum(d["lens"])[:-1])):
                refs[int(i)] = a
            if "info" in d.files:
                bulb_info.update({int(k): v for k, v in json.loads(str(d["info"])).items()})
            infeasible += int(d["n"]) - len(d["ids"])
            print(f"  planned {min(b0 + block, len(tasks))}/{len(tasks)} "
                  f"({time.time() - t0:.0f} s, {infeasible} infeasible)", flush=True)

    n_feasible = len(refs)
    if args.keep_infeasible:  # no known manoeuvre: empty guide path
        for i in range(len(candidates)):
            if i not in refs:
                refs[i] = np.zeros((0, 3), np.float32)
                candidates[i]["feasible"] = False
    keep = sorted(refs)
    if args.min_segments > 0:
        keep = [i for i in keep if len(refs[i]) and count_segments(refs[i]) >= args.min_segments]
    if args.bulb_only:
        keep = [i for i in keep if bulb_info.get(i, {}).get("bulb")]
    scenario = [candidates[i] for i in keep]
    for s, i in zip(scenario, keep):
        s["ref_segments"] = count_segments(refs[i]) if len(refs[i]) else 0
        s["ref_length_m"] = round(len(refs[i]) * 0.1, 2)
        if i in bulb_info:
            s.update({f"ref_{k}": v for k, v in bulb_info[i].items()})
    lengths = np.array([len(refs[i]) for i in keep])
    meta = {"mode": args.mode, "seed": args.seed, "max_segments": args.max_segments,
            "n_sampled": len(candidates), "n_feasible": n_feasible, "n_infeasible": infeasible,
            "min_segments": args.min_segments, "n_kept": len(keep),
            "rejected_start_collision": rejected, "end_angle_max": args.end_angle_max,
            "hard_corner": bool(args.hard_corner), "keep_infeasible": bool(args.keep_infeasible),
            "x_margin": fixed_c.x_margin, "bulb": args.bulb,
            "n_bulb": sum(bool(s.get("ref_bulb")) for s in scenario),
            "bulb_only": bool(args.bulb_only)}
    np.savez_compressed(
        out,
        poses=np.concatenate([refs[i] for i in keep]),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        scenarios=np.array(json.dumps(scenario)),
        meta=np.array(json.dumps(meta)),
    )
    seg = np.bincount([s["ref_segments"] for s in scenario])
    print(json.dumps(meta, indent=1))
    print("reference segments:", {k: int(v) for k, v in enumerate(seg) if v})
    if args.end_angle_max > 0:
        angle = np.array([s["params"]["crop"]["end_angle_deg"] for s in scenario])
        angles = np.array([c["params"]["crop"]["end_angle_deg"] for c in candidates])
        cuts = np.linspace(-args.end_angle_max, args.end_angle_max, 8)
        print("feasible per angle:", {f"{a:+.0f}..{b:+.0f}": f"{int(((angle >= a) & (angle < b)).sum())}/"
                                       f"{int(((angles >= a) & (angles < b)).sum())}"
                                       for a, b in zip(cuts[:-1], cuts[1:])})
    print(f"-> {out} ({time.time() - t0:.0f} s planning)")


if __name__ == "__main__":
    main()
