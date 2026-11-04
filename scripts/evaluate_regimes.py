"""Examen de una politica en los 5 regimenes del protocolo.

Ejecuta la politica en cada escenario del conjunto fijo (scripts/build_eval_set.py)
y calcula las metricas del protocolo por regimen:
  principales: exito, colision (separada del exito), error final en los
               exitos, reconocimiento de casos inviables (frontera).
  secundarias: tiempo, distancia, holgura minima a las filas, brusquedad de
               las ordenes, numero de tramos, uso de la direccion.
El intervalo de confianza de las tasas es de Wilson al 95 %.

"Reconocer" un caso inviable = no chocar en el (pararse o no intentar la
maniobra cuenta como reconocerlo). La politica no tiene una accion explicita
de abortar.

Uso:
  uv run python scripts/evaluate_regimes.py --model runs/A/seed_0/best_model.zip
  -> runs/A/seed_0/exam_eval_set_v1/{episodes.csv, summary.json, summary.md}
  uv run python scripts/evaluate_regimes.py --model runs/F/seed_0/student_best.pt \\
      --config configs/train_F.yaml --geometry blind
  -> runs/F/seed_0/geometria_ciego/exam_eval_set_v1/...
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

REGIME_NAMES = {
    "id": "Dentro de distribucion",
    "ood_geometry": "OOD geometria",
    "ood_dynamics": "OOD dinamica",
    "ood_joint": "OOD conjunta",
    "feasibility_edge": "Frontera de factibilidad",
    "nominal": "Nominal + ruido (diagnostico)",
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def run_episode(env, policy, scen: dict) -> dict:
    base = env.unwrapped
    p = EpisodeParams(vehicle=VehicleParams(**scen["params"]["vehicle"]),
                      crop=CropParams(**scen["params"]["crop"]))
    obs, _ = env.reset(seed=scen["id"], options={"params": p, "start": scen["start"]})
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
    return {
        "id": scen["id"], "regime": scen["regime"], "feasible": int(scen["feasible"]),
        # llegar a la tolerancia rozando una fila en el mismo paso no es un exito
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
        "feasibility_margin": scen["feasibility_margin"],
        "r_min": scen["r_min"],
        "headland_width": p.crop.headland_width, "row_spacing": p.crop.row_spacing,
        "n_lanes": p.crop.n_lanes, "L": p.vehicle.L, "delta_max_deg": p.vehicle.delta_max_deg,
        "tau_v": p.vehicle.tau_v, "tau_delta": p.vehicle.tau_delta,
        "ref_segments": scen.get("ref_segments", ""),
    }


def summarize(rows: list[dict]) -> dict:
    def mean(key, sub):
        vals = [r[key] for r in sub if r[key] != float("inf")]
        return float(np.mean(vals)) if vals else None

    out = {}
    for regime in EvalRegime:
        sub = [r for r in rows if r["regime"] == regime.value]
        if not sub:
            continue
        feas = [r for r in sub if r["feasible"]]
        infeas = [r for r in sub if not r["feasible"]]
        succ = [r for r in sub if r["success"]]
        k = len(succ)
        kf = sum(r["success"] for r in feas)
        s = {
            "n": len(sub), "n_feasible": len(feas),
            "success_rate": k / len(sub), "success_ci95": wilson(k, len(sub)),
            "success_rate_feasible": kf / len(feas) if feas else None,
            "success_ci95_feasible": wilson(kf, len(feas)) if feas else None,
            "collision_rate": sum(r["collided"] for r in sub) / len(sub),
            "timeout_rate": sum(r["timeout"] for r in sub) / len(sub),
            "dpos_success": mean("dpos", succ), "dtheta_success": mean("dtheta_deg", succ),
            "time_s_success": mean("time_s", succ), "path_len_success": mean("path_len", succ),
            "segments_success": mean("segments", succ),
            "min_row_dist": mean("min_row_dist", sub),
            "smooth_v": mean("smooth_v", sub), "smooth_delta_deg": mean("smooth_delta_deg", sub),
            "steer_usage": mean("steer_usage", sub),
        }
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
    lines = [f"# Examen: `{model}`", "", f"Conjunto: `{eval_set}`. Tasas con IC de Wilson al 95 %.", "",
             "| Regimen | n (factibles) | Exito | Exito en factibles | Colision | Tiempo agotado | Reconoce inviables |",
             "|---|---|---|---|---|---|---|"]
    for reg, s in summary.items():
        lines.append(
            f"| {REGIME_NAMES[reg]} | {s['n']} ({s['n_feasible']}) | {fmt_pct(s['success_rate'], s['success_ci95'])} "
            f"| {fmt_pct(s['success_rate_feasible'], s['success_ci95_feasible'])} | {fmt_pct(s['collision_rate'])} "
            f"| {fmt_pct(s['timeout_rate'])} | {fmt_pct(s.get('recognition_rate'), s.get('recognition_ci95'))} |")
    lines += ["", "| Regimen | Error pos. [m] | Error ang. [°] | Tiempo [s] | Distancia [m] | Tramos | Holgura filas [m] | Brusquedad v [m/s] | Brusquedad δ [°] | Uso de δmax |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for reg, s in summary.items():
        lines.append(
            f"| {REGIME_NAMES[reg]} | {fmt(s['dpos_success'])} | {fmt(s['dtheta_success'], 1)} | {fmt(s['time_s_success'], 1)} "
            f"| {fmt(s['path_len_success'], 1)} | {fmt(s['segments_success'], 1)} | {fmt(s['min_row_dist'])} "
            f"| {fmt(s['smooth_v'], 3)} | {fmt(s['smooth_delta_deg'], 1)} | {fmt(s['steer_usage'])} |")
    lines += ["", "Error, tiempo, distancia y tramos: solo en los episodios con exito. Brusquedad: cambio medio de la orden entre pasos."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ruta .zip de SB3, o 'random'")
    ap.add_argument("--config", default="configs/train_A.yaml")
    ap.add_argument("--eval-set", default="data/eval/eval_set_v1.json")
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--geometry", choices=["map", "blind"], default=None,
                    help="alumno del paso F (.pt): geometria del mapa o estimada")
    ap.add_argument("--mu-mode", choices=["true", "center_dyn", "center_all"], default="true",
                    help="oraculo E: parametros reales, o sustituidos por el centro de los "
                         "rangos de entrenamiento (solo los del vehiculo, o todos) para medir "
                         "cuanto vale esa informacion")
    ap.add_argument("--unmodeled-level", type=float, default=0.0,
                    help="dinamica no modelada en el examen (0 = simulador normal, aunque la "
                         "config de entrenamiento la tenga)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no imprime "δ" en cp1252

    data = json.load(open(args.eval_set, encoding="utf-8"))
    env = build_env(load_config(args.config), unmodeled_level=args.unmodeled_level)
    if args.model == "random":
        policy = lambda obs: env.action_space.sample()  # noqa: E731
        outdir = Path(args.outdir or "runs/random")
    elif args.model.endswith(".pt"):  # alumno del paso F + profesor E
        from headland_rl.adaptation import load_student

        policy = load_student(args.model, None if args.geometry is None else args.geometry == "map")
        mode = "mapa" if policy.geometry_from_map else "ciego"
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

            # mu normalizada a [0, 1]: 0.5 es el centro del rango de entrenamiento
            lo = BASE_DIM + (GEOM.stop if args.mu_mode == "center_dyn" else 0)

            def policy(obs):
                o = np.array(obs, dtype=np.float32, copy=True)
                o[lo:BASE_DIM + PRIV_DIM] = 0.5
                return predict(o)

            outdir = Path(args.outdir or Path(args.model).parent / f"mu_{args.mu_mode}")
    outdir = outdir / f"exam_{Path(args.eval_set).stem}"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    for k, scen in enumerate(data["scenarios"], start=1):
        rows.append(run_episode(env, policy, scen))
        if k % 50 == 0:
            print(f"  {k}/{len(data['scenarios'])}")

    with open(outdir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    meta = {"model": args.model, "eval_set": args.eval_set, "deterministic": not args.stochastic,
            "geometry": args.geometry, "mu_mode": args.mu_mode,
            "unmodeled_level": args.unmodeled_level}
    with open(outdir / "summary.json", "w") as f:
        json.dump({"meta": meta, "regimes": summary}, f, indent=1)
    md = to_markdown(summary, args.model, args.eval_set)
    (outdir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {outdir}")


if __name__ == "__main__":
    main()
