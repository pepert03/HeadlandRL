"""Exam of a policy on the 5 regimes of the protocol.

Runs the policy on every scenario of the fixed set (scripts/build_eval_set.py)
and computes the protocol metrics per regime:
  primary:   success, collision (separate from success), final error on
             successes, recognition of infeasible cases (feasibility edge).
  secondary: time, distance, minimum clearance to the rows, command
             roughness, number of segments, steering usage.
Confidence intervals of the rates are 95 % Wilson intervals.

"Recognising" an infeasible case = not colliding in it (stopping or not
attempting the manoeuvre counts as recognising it). The policy has no explicit
abort action.

Robustness exam (17 Nov 2026), everything off by default:
  --sensor-level x     noise in what the sensors measure (1 = NOMINAL_SENSOR)
  --gps-level x        persistent localisation errors: bias, jumps and delay (1 = NOMINAL_GPS)
  --held-out-level x  dynamics unknown to both training and the filter (envs/held_out.py)
  --alley-m N            after arriving, a simple follower must drive N metres into the alley without touching
                       (column success_row; the usual success is unchanged)
  left turn            scenario field `mirror` (eval_set_v2): the mirror image of the world is simulated
Success is also reported counting only manoeuvres of at most 5 segments, which is the limit used to
label a scenario as feasible.

Usage:
  uv run python scripts/evaluate_regimes.py --model runs/A/seed_0/best_model.zip
  -> runs/A/seed_0/exam_eval_set_v1/{episodes.csv, summary.json, summary.md}
  uv run python scripts/evaluate_regimes.py --model runs/F/seed_0/student_best.pt \\
      --config configs/train_F.yaml --geometry blind
  -> runs/F/seed_0/geometry_blind/exam_eval_set_v1/...
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from headland_rl.config import build_env, load_config
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
from headland_rl.envs.randomization import EvalRegime

MAX_SEGMENTS = 5  # maximum segments of an acceptable manoeuvre (the limit in build_eval_set.py)

REGIME_NAMES = {
    "id": "In distribution",
    "ood_geometry": "OOD geometry",
    "ood_dynamics": "OOD dynamics",
    "ood_joint": "OOD joint",
    "feasibility_edge": "Feasibility edge",
    "nominal": "Nominal + noise (diagnostic)",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def run_episode(env, policy, scenario: dict, alley_m: float = 0.0) -> dict:
    base = env.unwrapped
    p = EpisodeParams(vehicle=VehicleParams(**scenario["params"]["vehicle"]),
                      crop=CropParams(**scenario["params"]["crop"]))
    obs, _ = env.reset(seed=scenario["id"], options={"params": p, "start": scenario["start"],
                                                  "mirror": bool(scenario.get("mirror", False))})
    states, cmds = [base._state.copy()], []
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(policy(obs))
        done = term or trunc
        states.append(base._state.copy())
        cmds.append(base._prev_action.copy())
    st, cm = np.array(states), np.array(cmds)
    dcmd = np.abs(np.diff(cm, axis=0)) if len(cm) > 1 else np.zeros((1, 2))
    moved = bool(np.any(np.abs(st[:, 3]) > 0.05))
    ok = bool(info["success"] and not info["collided"])
    alley_columns = {}
    if alley_m > 0:
        # demanding success: besides arriving, drive `alley_m` metres into the alley without touching the rows
        c = base.continue_into_lane(alley_m) if ok else {"ok": False, "reason": "", "clearance": float("nan")}
        alley_columns = {"success_row": int(ok and c["ok"]), "alley_cause": c["reason"],
                       "alley_clearance": c["clearance"]}
    return {
        "id": scenario["id"], "regime": scenario["regime"], "feasible": int(scenario["feasible"]),
        # reaching the tolerance while grazing a row in the same step is not a success
        "success": int(info["success"] and not info["collided"]), "collided": int(info["collided"]),
        "timeout": int(info["timeout"] and not info["success"] and not info["collided"]),
        "reason": info["collision_reason"],
        "dpos": info["dpos"], "dtheta_deg": info["dtheta_deg"],
        "time_s": info["steps"] * base.dt,
        "path_len": float(np.sum(np.hypot(*np.diff(st[:, :2], axis=0).T))),
        "min_row_dist": info["min_row_dist"],
        "smooth_v": float(dcmd[:, 0].mean()),
        "smooth_delta_deg": float(np.degrees(dcmd[:, 1].mean())),
        "segments": info["gear_switches"] + 1 if moved else 0,
        "steer_usage": float(np.mean(np.abs(st[:, 4])) / p.vehicle.delta_max),
        "feasibility_margin": scenario["feasibility_margin"],
        "r_min": scenario["r_min"],
        "headland_width": p.crop.headland_width, "row_spacing": p.crop.row_spacing,
        "n_lanes": p.crop.n_lanes, "L": p.vehicle.L, "delta_max_deg": p.vehicle.delta_max_deg,
        "tau_v": p.vehicle.tau_v, "tau_delta": p.vehicle.tau_delta,
        "ref_segments": scenario.get("ref_segments", ""),
        "mirror": int(bool(scenario.get("mirror", False))),
        **alley_columns,
        # hybrid solution (experiments/09_hybrid): why control was handed to the learned policy
        **({"trigger": policy.trigger or ""} if hasattr(policy, "trigger") else {}),
        # plan of the classical tracker (alone or inside the hybrid): margin used and segments
        **(_plan_info(getattr(policy, "tracker", policy)) if hasattr(getattr(policy, "tracker", policy), "margin_used")
           else {}),
        # policy-specific columns (rollout, experiments/10_rollout)
        **(getattr(policy, "extra", None) or {}),
    }


def _plan_info(tr) -> dict:
    segs = tr.segs or []
    out = {"margin_used": "" if tr.margin_used is None else tr.margin_used, "plan_segments": len(segs),
           "plan_length": float(sum(np.sum(np.hypot(*np.diff(s[0][:, :2], axis=0).T)) for s in segs))}
    fp = getattr(tr, "first_plan", None)  # initial plan, before replanning (what the selector sees)
    if fp is not None:
        out.update(plan0_margin="" if fp["margin"] is None else fp["margin"], plan0_segments=fp["segments"],
                   plan0_length=fp["length"])
    return out


def summarize(rows: list[dict]) -> dict:
    def mean(key, subset):
        vals = [r[key] for r in subset if r[key] != float("inf")]
        return float(np.mean(vals)) if vals else None

    out = {}
    for regime in EvalRegime:
        subset = [r for r in rows if r["regime"] == regime.value]
        if not subset:
            continue
        feas = [r for r in subset if r["feasible"]]
        infeas = [r for r in subset if not r["feasible"]]
        succ = [r for r in subset if r["success"]]
        k = len(succ)
        kf = sum(r["success"] for r in feas)
        # with the same segment limit used to label the scenario as feasible
        kf5 = sum(r["success"] and r["segments"] <= MAX_SEGMENTS for r in feas)
        s = {
            "n": len(subset), "n_feasible": len(feas),
            "success_rate": k / len(subset), "success_ci95": wilson(k, len(subset)),
            "success_rate_feasible": kf / len(feas) if feas else None,
            "success_ci95_feasible": wilson(kf, len(feas)) if feas else None,
            "success_rate_feasible_seg5": kf5 / len(feas) if feas else None,
            "success_in_infeasible": sum(r["success"] for r in infeas),
            "collision_rate": sum(r["collided"] for r in subset) / len(subset),
            "timeout_rate": sum(r["timeout"] for r in subset) / len(subset),
            "dpos_success": mean("dpos", succ), "dtheta_success": mean("dtheta_deg", succ),
            "time_s_success": mean("time_s", succ), "path_len_success": mean("path_len", succ),
            "segments_success": mean("segments", succ),
            "min_row_dist": mean("min_row_dist", subset),
            "smooth_v": mean("smooth_v", subset), "smooth_delta_deg": mean("smooth_delta_deg", subset),
            "steer_usage": mean("steer_usage", subset),
        }
        if "success_row" in subset[0]:
            kc = sum(r["success_row"] for r in feas)
            s["success_alley_rate_feasible"] = kc / len(feas) if feas else None
            s["success_alley_ci95_feasible"] = wilson(kc, len(feas)) if feas else None
        if infeas:
            rec = sum(not r["collided"] for r in infeas)
            s["n_infeasible"] = len(infeas)
            s["recognition_rate"] = rec / len(infeas)
            s["recognition_ci95"] = wilson(rec, len(infeas))
        out[regime.value] = s
    return out


def fmt_pct(x, ci=None) -> str:
    if x is None:
        return "-"
    txt = f"{100 * x:.0f} %"
    return txt + (f" [{100 * ci[0]:.0f}-{100 * ci[1]:.0f}]" if ci else "")


def fmt(x, d=2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def to_markdown(summary: dict, model: str, eval_set: str) -> str:
    lines = [f"# Exam: `{model}`", "", f"Set: `{eval_set}`. Rates with 95 % Wilson CI.", "",
             "| Regime | n (feasible) | Success | Success on feasible | Collision | Timeout | Recognises infeasible |",
             "|---|---|---|---|---|---|---|"]
    for reg, s in summary.items():
        lines.append(
            f"| {REGIME_NAMES[reg]} | {s['n']} ({s['n_feasible']}) | {fmt_pct(s['success_rate'], s['success_ci95'])} "
            f"| {fmt_pct(s['success_rate_feasible'], s['success_ci95_feasible'])} | {fmt_pct(s['collision_rate'])} "
            f"| {fmt_pct(s['timeout_rate'])} | {fmt_pct(s.get('recognition_rate'), s.get('recognition_ci95'))} |")
    lines += ["", "| Regime | Pos. error [m] | Ang. error [°] | Time [s] | Distance [m] | Segments | Row clearance [m] | Roughness v [m/s] | Roughness δ [°] | Use of δmax |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for reg, s in summary.items():
        lines.append(
            f"| {REGIME_NAMES[reg]} | {fmt(s['dpos_success'])} | {fmt(s['dtheta_success'], 1)} | {fmt(s['time_s_success'], 1)} "
            f"| {fmt(s['path_len_success'], 1)} | {fmt(s['segments_success'], 1)} | {fmt(s['min_row_dist'])} "
            f"| {fmt(s['smooth_v'], 3)} | {fmt(s['smooth_delta_deg'], 1)} | {fmt(s['steer_usage'])} |")
    lines += ["", "Error, time, distance and segments: successful episodes only. Roughness: mean change of the command between steps."]
    has_alley = any("success_alley_rate_feasible" in s for s in summary.values())
    lines += ["", "| Regime | Success on feasible | ...with 5 segments or fewer | Successes on infeasible |"
              + (" Success continuing into the alley |" if has_alley else ""), "|---|---|---|---|" + ("---|" if has_alley else "")]
    for reg, s in summary.items():
        lines.append(
            f"| {REGIME_NAMES[reg]} | {fmt_pct(s['success_rate_feasible'])} | {fmt_pct(s['success_rate_feasible_seg5'])} "
            f"| {s['success_in_infeasible']} |"
            + (f" {fmt_pct(s.get('success_alley_rate_feasible'), s.get('success_alley_ci95_feasible'))} |" if has_alley else ""))
    return "\n".join(lines) + "\n"


def make_policy(args, env):
    """(policy obs -> action, output folder) according to --model."""
    if args.model.startswith("classical:"):
        # classical baseline: Hybrid A* + tracker (experiments/07_benchmark/classical.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/07_benchmark"))
        import classical

        vehicle = args.model.split(":", 1)[1]
        return classical.make_policy(env, vehicle=vehicle), Path(args.outdir or f"runs/classical_{vehicle}")
    if args.model.startswith("hybrid:"):
        # classical + learned policy (experiments/09_hybrid/hybrid.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/09_hybrid"))
        import hybrid

        spec = args.model.split(":", 1)[1]
        pol = hybrid.make_policy(env, spec)
        parts = spec.split(":")
        tag = "_".join([parts[0]] + [p.split("=")[0] for p in parts[2:]])
        return pol, Path(args.outdir or Path(parts[1]).parent / f"hibrido_{tag}")
    if args.model.startswith(("shield:", "mppi:", "stop:")):
        # latent world model (experiments/04_latent_world_model): shield or stop alarm on top of
        # F_pert, or MPPI
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/04_latent_world_model"))
        kind, spec = args.model.split(":", 1)
        mod = __import__(kind)
        parts = spec.split(":")
        tag = "_".join([kind] + [p.replace("=", "") for p in parts if "=" in p])
        return mod.make_policy(env, spec), Path(args.outdir or Path(parts[0]).parent / tag)
    if args.model.startswith("rollout:"):
        # F_pert (or oracle E_pert) imagining with the nominal simulator before acting (experiments/10_rollout)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/10_rollout"))
        import rollout

        spec = args.model.split(":", 1)[1]
        parts = spec.split(":")
        tag = "_".join(["rollout"] + [p.replace("=", "") for p in parts[1:]])
        return rollout.make_policy(env, spec), Path(args.outdir or Path(parts[0]).parent / tag)
    if args.model.startswith("latent:"):
        # latent world model with a value function trained in MuJoCo (experiments/21_latent)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/21_latent"))
        import latent

        spec = args.model.split(":", 1)[1]
        return latent.make_policy(env, spec), Path(args.outdir or Path(spec.split(":")[0]).parent / "exam")
    if args.model.startswith("no_policies"):
        # the experiment 10 planner with classical candidates instead of learned policies
        # (experiments/14_foundations/no_policies.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/14_foundations"))
        import no_policies

        spec = args.model.split(":", 1)[1] if ":" in args.model else ""
        return no_policies.make_policy(env, spec), Path(args.outdir or "runs/no_policies")
    if args.model.startswith("mppi_ha"):
        # paper baseline: Hybrid A* + MPPI with the identified vehicle (experiments/38_mppi)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/38_mppi"))
        import mppi as mppi_ha

        spec = args.model.split(":", 1)[1] if ":" in args.model else ""
        return mppi_ha.make_policy(env, spec), Path(args.outdir or "runs/mppi38/standalone")
    if args.model.startswith("opt_ha"):
        # paper baseline: Hybrid A* + trajectory optimisation (experiments/39_revision)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/39_revision"))
        import trajopt

        spec = args.model.split(":", 1)[1] if ":" in args.model else ""
        return trajopt.make_policy(env, spec), Path(args.outdir or "runs/rev39/standalone")
    if args.model.startswith("distilled:"):
        # the experiment 10 planner distilled into a single network (experiments/12_distillation)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/12_distillation"))
        import distilled

        spec = args.model.split(":", 1)[1]
        parts = spec.split(":")
        tag = "_".join(["distilled"] + [p.replace("=", "") for p in parts[1:]])
        return distilled.make_policy(env, spec), Path(args.outdir or Path(parts[0]).parent / tag)
    if args.model.startswith("ls:"):
        # oracle E with the classical least-squares estimator instead of the student
        from headland_rl.classical.identification import ClassicalEstimatorPolicy

        teacher = args.model.split(":", 1)[1]
        return (ClassicalEstimatorPolicy(teacher, env),
                Path(args.outdir or Path(teacher).parent / "classical_estimator"))
    if args.model == "random":
        policy = lambda obs: env.action_space.sample()  # noqa: E731
        outdir = Path(args.outdir or "runs/random")
    elif args.model.endswith(".pt"):  # step F student + teacher E
        from headland_rl.adaptation import load_student

        policy = load_student(args.model, None if args.geometry is None else args.geometry == "map")
        mode = "local_map" if policy.geometry_from_map else "blind"
        outdir = Path(args.outdir or Path(args.model).parent / f"geometria_{mode}")
    else:
        from stable_baselines3 import PPO

        model = PPO.load(args.model)
        predict = lambda obs: model.predict(obs, deterministic=not args.stochastic)[0]  # noqa: E731
        if args.mu_mode == "true":
            policy = predict
            outdir = Path(args.outdir or Path(args.model).parent)
        else:
            from headland_rl.adaptation import BASE_DIM, GEOM, PRIV_DIM

            # mu normalised to [0, 1]: 0.5 is the centre of the training range
            lo = BASE_DIM + (GEOM.stop if args.mu_mode == "center_dyn" else 0)

            def policy(obs):
                o = np.array(obs, dtype=np.float32, copy=True)
                o[lo:BASE_DIM + PRIV_DIM] = 0.5
                return predict(o)

            outdir = Path(args.outdir or Path(args.model).parent / f"mu_{args.mu_mode}")
    return policy, outdir


_W: dict = {}


def _worker_init(args) -> None:
    import torch

    torch.set_num_threads(1)  # several processes on few cores: one torch thread each
    env = _build(args)
    _W["env"], _W["policy"], _W["alley_m"] = env, make_policy(args, env)[0], args.alley_m


def _worker_run(scenario: dict) -> dict:
    return run_episode(_W["env"], _W["policy"], scenario, _W["alley_m"])


def _build(args):
    cfg = load_config(args.config)
    if args.no_clip_privileged:
        cfg["clip_privileged"] = False
    extra = {"max_steps": args.max_steps} if args.max_steps else {}
    return build_env(cfg, unmodeled_level=args.unmodeled_level, sensor_level=args.sensor_level,
                     held_out_level=args.held_out_level, gps_level=args.gps_level, physics=args.physics,
                     terrain_level=args.terrain_level, terrain_range=None, sensor_range=None,
                     terrain_family=args.terrain_family, **extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="SB3 .zip path, student .pt, 'random', 'classical:real|nominal' (Hybrid A* + "
                    "tracker) or 'ls:<oracle .zip>' (oracle with classical estimator)")
    ap.add_argument("--config", default="configs/train_A.yaml")
    ap.add_argument("--eval-set", default="data/eval/eval_set_v1.json")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--geometry", choices=["map", "blind"], default=None,
                    help="step F student (.pt): geometry from the map or estimated")
    ap.add_argument("--mu-mode", choices=["true", "center_dyn", "center_all"], default="true",
                    help="oracle E: true parameters, or replaced by the centre of the "
                         "training ranges (vehicle ones only, or all) to measure "
                         "how much that information is worth")
    ap.add_argument("--unmodeled-level", type=float, default=0.0,
                    help="unmodelled dynamics in the exam (0 = normal simulator, even if the "
                         "training config has it)")
    ap.add_argument("--gps-level", type=float, default=0.0,
                    help="persistent localisation errors: bias, jumps and delay (1 = NOMINAL_GPS in "
                         "envs/held_out.py; experiment 14)")
    ap.add_argument("--sensor-level", type=float, default=0.0,
                    help="sensor noise (1 = NOMINAL_SENSOR in envs/held_out.py)")
    ap.add_argument("--physics", default="bicycle", choices=["bicycle", "mujoco"],
                    help="engine that moves the vehicle: the usual model or MuJoCo (experiment 20)")
    ap.add_argument("--terrain-level", type=float, default=0.0,
                    help="with --physics mujoco: 0 = firm and flat, 1 = field, 2 = hard field")
    ap.add_argument("--terrain-family", default="field", choices=["field", "mud", "hillside"],
                    help="with --physics mujoco: field = the usual terrains (--terrain-level); mud (mud) and hillside (slope) = "
                         "terrains no training has seen (experiment 34)")
    ap.add_argument("--held-out-level", type=float, default=0.0,
                    help="held-out dynamics: unknown to both training and the filter")
    ap.add_argument("--alley-m", type=float, default=0.0,
                    help="metres to drive into the alley after arriving (0 = not checked)")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="maximum steps per episode (0 = those in the config); e.g. twice as many with a "
                         "vehicle at half speed")
    ap.add_argument("--no-clip-privileged", action="store_true",
                    help="the oracle receives the parameters unclipped outside the training ranges")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes (useful for the classical baseline, which plans)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console cannot print "δ" in cp1252

    data = json.load(open(args.eval_set, encoding="utf-8"))
    env = _build(args)
    policy, outdir = make_policy(args, env)
    outdir = outdir / f"exam_{Path(args.eval_set).stem}"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.workers > 1:
        import multiprocessing as mp

        # spawn, not fork: the main process has already loaded torch (with its threads) and a fork can
        # inherit a held lock and block the workers forever (this happened on CESGA)
        with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init, initargs=(args,)) as pool:
            for k, r in enumerate(pool.imap(_worker_run, data["scenarios"]), start=1):
                rows.append(r)
                if k % 50 == 0:
                    print(f"  {k}/{len(data['scenarios'])}", flush=True)
    else:
        for k, scenario in enumerate(data["scenarios"], start=1):
            rows.append(run_episode(env, policy, scenario, args.alley_m))
            if k % 50 == 0:
                print(f"  {k}/{len(data['scenarios'])}")

    with open(outdir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    meta = {"model": args.model, "config": args.config, "eval_set": args.eval_set,
            "deterministic": not args.stochastic,
            "geometry": args.geometry, "mu_mode": args.mu_mode,
            "unmodeled_level": args.unmodeled_level, "sensor_level": args.sensor_level, "gps_level": args.gps_level,
            "held_out_level": args.held_out_level, "alley_m": args.alley_m, "physics": args.physics,
            "terrain_level": args.terrain_level, "terrain_family": args.terrain_family,
            "clip_privileged": not args.no_clip_privileged}
    with open(outdir / "summary.json", "w") as f:
        json.dump({"meta": meta, "regimes": summary}, f, indent=1)
    md = to_markdown(summary, args.model, args.eval_set)
    (outdir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {outdir}")


if __name__ == "__main__":
    main()
