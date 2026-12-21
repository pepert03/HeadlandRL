"""JEPA surprise as a detector: AUC against collisions, perturbations and infeasible scenarios.

  uv run python experiments/02_safety_monitor/surprise.py \
      --student runs/F_jepa/seed_0/student_best.pt --levels 0 1
  -> experiments/02_safety_monitor/results/{surprise.npz, auc.md}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import ROOT, auc, build_env, load_config, scenario_params, scenarios  # noqa: E402
from headland_rl.adaptation import load_student  # noqa: E402
from headland_rl.envs.unmodeled import sample_unmodeled  # noqa: E402
from monitor import PhysicalMonitor, SurpriseMonitor  # noqa: E402


def episode(env, policy, mon, scenario, un, lead_steps: int):
    obs, _ = env.reset(seed=scenario["id"], options={"params": scenario_params(scenario), "start": scenario["start"],
                                                  "unmodeled": un})
    mon.reset()
    s, done = [], False
    while not done:
        a = policy(obs)
        s.append(mon.update(obs, a))
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    s = np.array(s)
    # for collisions: maximum surprise BEFORE the last lead_steps (advance warning)
    early = s[:-lead_steps] if info["collided"] and len(s) > lead_steps else s
    return {"max": np.nanmax(s) if np.isfinite(s).any() else 0.0,
            "max_early": np.nanmax(early) if np.isfinite(early).any() else 0.0,
            "mean": np.nanmean(s) if np.isfinite(s).any() else 0.0,
            "collided": bool(info["collided"]), "success": bool(info["success"] and not info["collided"]),
            "perturbed": un.active(), "feasible": bool(scenario["feasible"]), "series": s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="configs/train_F_jepa.yaml")
    ap.add_argument("--levels", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_dynamics", "feasibility_edge"])
    ap.add_argument("--lead", type=float, default=1.0, help="seconds of advance warning required for a collision")
    ap.add_argument("--monitor", choices=["jepa", "physical", "world"], default="jepa",
                    help="jepa: latent surprise; physical: error when predicting the real motion "
                         "with the nominal model (predictor from experiment 08, --phys); world: collision "
                         "risk imagined with the world model of experiment 04 (--world, --h)")
    ap.add_argument("--phys", default=None, help="physical_predictor.pt (with --monitor physical)")
    ap.add_argument("--world", default=None, help="model.pt from experiment 04 (with --monitor world)")
    ap.add_argument("--h", type=int, default=10, help="imagined steps (with --monitor world)")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    env = build_env(load_config(str(ROOT / args.config)))
    policy = load_student(args.student)
    if args.monitor == "world":
        sys.path.insert(0, str(HERE.parent / "04_latent_world_model"))
        from stop_alarm import WorldModelMonitor

        mon = WorldModelMonitor(str(ROOT / args.world), args.h)
    else:
        mon = SurpriseMonitor(policy) if args.monitor == "jepa" else PhysicalMonitor(policy, args.phys)
    lead = int(round(args.lead / env.unwrapped.dt))
    eps = []
    for level in args.levels:
        for s in scenarios(args.regimes, feasible_only=False):
            un = sample_unmodeled(np.random.default_rng(s["id"]), level)
            eps.append({**episode(env, policy, mon, s, un, lead), "level": level, "regime": s["regime"]})
        print(f"level {level}: {len(eps)} episodes", flush=True)

    mx = np.array([e["max"] for e in eps])
    early = np.array([e["max_early"] for e in eps])
    lines = ["| Detector | Signal | AUC |", "|---|---|---|",
             f"| Collision (warning {args.lead:g} s ahead) | earlier max. surprise | "
             f"{auc(early, np.array([e['collided'] for e in eps])):.3f} |",
             f"| Unmodelled perturbation | max. surprise | {auc(mx, np.array([e['perturbed'] for e in eps])):.3f} |"]
    edge = [e for e in eps if e["regime"] == "feasibility_edge"]
    if edge:
        lines.append(f"| Infeasible scenario | max. surprise | "
                     f"{auc(np.array([e['max'] for e in edge]), np.array([not e['feasible'] for e in edge])):.3f} |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "auc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(out / "surprise.npz",
                        series=np.array([e["series"] for e in eps], dtype=object),
                        **{k: np.array([e[k] for e in eps]) for k in
                           ["max", "max_early", "mean", "collided", "success", "perturbed", "feasible", "level"]})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
