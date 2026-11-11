"""Sorpresa JEPA como detector: AUC frente a choques, perturbaciones e imposibles.

  uv run python experiments/02_monitor_seguridad/sorpresa.py \
      --student runs/F_jepa/seed_0/student_best.pt --levels 0 1
  -> experiments/02_monitor_seguridad/resultados/{sorpresa.npz, auc.md}
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from comun import ROOT, auc, build_env, load_config, scenario_params, scenarios  # noqa: E402
from headland_rl.adaptation import load_student  # noqa: E402
from headland_rl.envs.unmodeled import sample_unmodeled  # noqa: E402
from monitor import PhysicalMonitor, SurpriseMonitor  # noqa: E402


def episode(env, policy, mon, scen, un, lead_steps: int):
    obs, _ = env.reset(seed=scen["id"], options={"params": scenario_params(scen), "start": scen["start"],
                                                  "unmodeled": un})
    mon.reset()
    s, done = [], False
    while not done:
        a = policy(obs)
        s.append(mon.update(obs, a))
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    s = np.array(s)
    # para choques: sorpresa maxima ANTES de los ultimos lead_steps (aviso con antelacion)
    early = s[:-lead_steps] if info["collided"] and len(s) > lead_steps else s
    return {"max": np.nanmax(s) if np.isfinite(s).any() else 0.0,
            "max_early": np.nanmax(early) if np.isfinite(early).any() else 0.0,
            "mean": np.nanmean(s) if np.isfinite(s).any() else 0.0,
            "collided": bool(info["collided"]), "success": bool(info["success"] and not info["collided"]),
            "perturbed": un.active(), "feasible": bool(scen["feasible"]), "series": s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--config", default="configs/train_F_jepa.yaml")
    ap.add_argument("--levels", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--regimes", nargs="+", default=["id", "ood_dynamics", "feasibility_edge"])
    ap.add_argument("--lead", type=float, default=1.0, help="segundos de antelacion exigidos al aviso de choque")
    ap.add_argument("--monitor", choices=["jepa", "fisico", "mundo"], default="jepa",
                    help="jepa: sorpresa del latente; fisico: error al predecir el movimiento real "
                         "con el modelo nominal (predictor del experimento 08, --phys); mundo: riesgo de "
                         "choque imaginado con el modelo del mundo del experimento 04 (--mundo, --h)")
    ap.add_argument("--phys", default=None, help="predictor_fisico.pt (con --monitor fisico)")
    ap.add_argument("--mundo", default=None, help="modelo.pt del experimento 04 (con --monitor mundo)")
    ap.add_argument("--h", type=int, default=10, help="pasos imaginados (con --monitor mundo)")
    ap.add_argument("--out", default=str(HERE / "resultados"))
    args = ap.parse_args()

    env = build_env(load_config(str(ROOT / args.config)))
    policy = load_student(args.student)
    if args.monitor == "mundo":
        sys.path.insert(0, str(HERE.parent / "04_modelo_mundo_latente"))
        from parada import WorldModelMonitor

        mon = WorldModelMonitor(str(ROOT / args.mundo), args.h)
    else:
        mon = SurpriseMonitor(policy) if args.monitor == "jepa" else PhysicalMonitor(policy, args.phys)
    lead = int(round(args.lead / env.unwrapped.dt))
    eps = []
    for level in args.levels:
        for s in scenarios(args.regimes, feasible_only=False):
            un = sample_unmodeled(np.random.default_rng(s["id"]), level)
            eps.append({**episode(env, policy, mon, s, un, lead), "level": level, "regime": s["regime"]})
        print(f"nivel {level}: {len(eps)} episodios", flush=True)

    mx = np.array([e["max"] for e in eps])
    early = np.array([e["max_early"] for e in eps])
    lines = ["| Detector | Señal | AUC |", "|---|---|---|",
             f"| Choque (aviso {args.lead:g} s antes) | sorpresa máx. previa | "
             f"{auc(early, np.array([e['collided'] for e in eps])):.3f} |",
             f"| Perturbación no modelada | sorpresa máx. | {auc(mx, np.array([e['perturbed'] for e in eps])):.3f} |"]
    edge = [e for e in eps if e["regime"] == "feasibility_edge"]
    if edge:
        lines.append(f"| Escenario imposible | sorpresa máx. | "
                     f"{auc(np.array([e['max'] for e in edge]), np.array([not e['feasible'] for e in edge])):.3f} |")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "auc.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    np.savez_compressed(out / "sorpresa.npz",
                        series=np.array([e["series"] for e in eps], dtype=object),
                        **{k: np.array([e[k] for e in eps]) for k in
                           ["max", "max_early", "mean", "collided", "success", "perturbed", "feasible", "level"]})
    print("\n".join(lines))


if __name__ == "__main__":
    main()
