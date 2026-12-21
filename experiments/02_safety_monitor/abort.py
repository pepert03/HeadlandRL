"""Policy with an abort action: if the JEPA surprise exceeds the threshold for
`patience` consecutive steps, the vehicle stops and the episode counts as aborted.

Metrics per threshold: success, collisions, unnecessary aborts (on feasible scenarios
that the student without monitor completes) and recognition of infeasible ones (not colliding).

  uv run python experiments/02_safety_monitor/abort.py \
      --student runs/F_jepa/seed_0/student_best.pt --thresholds 0.05 0.1 0.2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from common import ROOT, build_env, load_config, scenario_params, scenarios  # noqa: E402
from headland_rl.adaptation import load_student  # noqa: E402
from headland_rl.envs.unmodeled import sample_unmodeled  # noqa: E402
from monitor import PhysicalMonitor, SurpriseMonitor  # noqa: E402

STOP = np.array([0.0, 0.0], dtype=np.float32)


def episode(env, policy, mon, scenario, un, thr: float | None, patience: int, hold_steps: int):
    obs, _ = env.reset(seed=scenario["id"], options={"params": scenario_params(scenario), "start": scenario["start"],
                                                  "unmodeled": un})
    mon.reset()
    over, aborted, done = 0, False, False
    while not done:
        a = policy(obs)
        s = mon.update(obs, a)
        over = over + 1 if (thr is not None and np.isfinite(s) and s > thr) else 0
        if over >= patience:
            aborted = True
            # stop: the stop command is held for a few steps to check that it does not collide while braking
            for _ in range(hold_steps):
                obs, _, term, trunc, info = env.step(STOP)
                if term or trunc:
                    break
            break
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return {"aborted": aborted, "collided": bool(info["collided"]),
            "success": bool(info["success"] and not info["collided"]) and not aborted}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="configs/train_F_jepa.yaml")
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.05, 0.1, 0.2])
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--level", type=float, default=0.5, help="unmodelled dynamics of the exam")
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_dynamics", "feasibility_edge"])
    ap.add_argument("--monitor", choices=["jepa", "physical"], default="jepa",
                    help="jepa: latent surprise; physical: error when predicting the real motion "
                         "with the nominal model (predictor from experiment 08, --phys)")
    ap.add_argument("--phys", default=None, help="physical_predictor.pt (with --monitor physical)")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    env = build_env(load_config(str(ROOT / args.config)))
    policy = load_student(args.student)
    mon = SurpriseMonitor(policy) if args.monitor == "jepa" else PhysicalMonitor(policy, args.phys)
    hold = int(round(2.0 / env.unwrapped.dt))
    scen_list = scenarios(args.regimes, feasible_only=False)
    perts = {s["id"]: sample_unmodeled(np.random.default_rng(s["id"]), args.level) for s in scen_list}

    base = {s["id"]: episode(env, policy, mon, s, perts[s["id"]], None, args.patience, hold) for s in scen_list}
    lines = ["| Threshold | Success (feasible) | Collisions | Unnecessary aborts | Recognises infeasible |",
             "|---|---|---|---|---|"]

    def row(name, results):
        feas = [s for s in scen_list if s["feasible"]]
        inf = [s for s in scen_list if not s["feasible"]]
        ok = np.mean([results[s["id"]]["success"] for s in feas])
        col = np.mean([results[s["id"]]["collided"] for s in scen_list])
        unnec = np.mean([results[s["id"]]["aborted"] for s in feas if base[s["id"]]["success"]] or [0])
        rec = np.mean([not results[s["id"]]["collided"] for s in inf]) if inf else float("nan")
        lines.append(f"| {name} | {ok:.0%} | {col:.0%} | {unnec:.0%} | {rec:.0%} |")

    row("no monitor", base)
    for thr in args.thresholds:
        results = {s["id"]: episode(env, policy, mon, s, perts[s["id"]], thr, args.patience, hold) for s in scen_list}
        row(f"{thr:g}", results)
        print(lines[-1], flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"abort_level{args.level:g}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
