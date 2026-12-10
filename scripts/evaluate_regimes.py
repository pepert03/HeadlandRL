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

Examen de robustez (17 nov 2026), todo apagado por defecto:
  --sensor-level x     ruido en lo que miden los sensores (1 = NOMINAL_SENSOR)
  --gps-level x        errores de localizacion que duran: sesgo, saltos y retardo (1 = NOMINAL_GPS)
  --reservada-level x  dinamica que ni el entrenamiento ni el filtro conocen (envs/reservada.py)
  --calle N            tras llegar, un seguidor sencillo debe avanzar N metros calle adentro sin tocar
                       (columna success_calle; el exito de siempre no cambia)
  giro a izquierdas    campo `mirror` del escenario (eval_set_v2): se simula el reflejo del mundo
Ademas se informa del exito contando solo las maniobras de como mucho 5 tramos, que es el limite con el
que se etiqueta un escenario como posible.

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

MAX_SEGMENTS = 5  # tramos maximos de una maniobra aceptable (el limite de build_eval_set.py)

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


def run_episode(env, policy, scen: dict, calle: float = 0.0) -> dict:
    base = env.unwrapped
    p = EpisodeParams(vehicle=VehicleParams(**scen["params"]["vehicle"]),
                      crop=CropParams(**scen["params"]["crop"]))
    obs, _ = env.reset(seed=scen["id"], options={"params": p, "start": scen["start"],
                                                  "mirror": bool(scen.get("mirror", False))})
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
    extra_calle = {}
    if calle > 0:
        # exito exigente: ademas de llegar, seguir `calle` metros calle adentro sin tocar las filas
        c = base.continuar_en_calle(calle) if ok else {"ok": False, "motivo": "", "holgura": float("nan")}
        extra_calle = {"success_calle": int(ok and c["ok"]), "calle_motivo": c["motivo"],
                       "calle_holgura": c["holgura"]}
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
        "mirror": int(bool(scen.get("mirror", False))),
        **extra_calle,
        # solucion hibrida (experiments/09_hibrido): por que paso el control a la politica aprendida
        **({"trigger": policy.trigger or ""} if hasattr(policy, "trigger") else {}),
        # plan del seguidor clasico (solo o dentro del hibrido): margen usado y tramos
        **(_plan_info(getattr(policy, "tracker", policy)) if hasattr(getattr(policy, "tracker", policy), "margin_used")
           else {}),
        # columnas propias de la politica (rollout, experiments/10_rollout)
        **(getattr(policy, "extra", None) or {}),
    }


def _plan_info(tr) -> dict:
    segs = tr.segs or []
    out = {"margin_used": "" if tr.margin_used is None else tr.margin_used, "plan_segments": len(segs),
           "plan_length": float(sum(np.sum(np.hypot(*np.diff(s[0][:, :2], axis=0).T)) for s in segs))}
    fp = getattr(tr, "first_plan", None)  # plan inicial, antes de replanificar (lo que ve el selector)
    if fp is not None:
        out.update(plan0_margin="" if fp["margin"] is None else fp["margin"], plan0_segments=fp["segments"],
                   plan0_length=fp["length"])
    return out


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
        # con el mismo limite de tramos con el que se etiqueto el escenario como posible
        kf5 = sum(r["success"] and r["segments"] <= MAX_SEGMENTS for r in feas)
        s = {
            "n": len(sub), "n_feasible": len(feas),
            "success_rate": k / len(sub), "success_ci95": wilson(k, len(sub)),
            "success_rate_feasible": kf / len(feas) if feas else None,
            "success_ci95_feasible": wilson(kf, len(feas)) if feas else None,
            "success_rate_feasible_seg5": kf5 / len(feas) if feas else None,
            "success_in_infeasible": sum(r["success"] for r in infeas),
            "collision_rate": sum(r["collided"] for r in sub) / len(sub),
            "timeout_rate": sum(r["timeout"] for r in sub) / len(sub),
            "dpos_success": mean("dpos", succ), "dtheta_success": mean("dtheta_deg", succ),
            "time_s_success": mean("time_s", succ), "path_len_success": mean("path_len", succ),
            "segments_success": mean("segments", succ),
            "min_row_dist": mean("min_row_dist", sub),
            "smooth_v": mean("smooth_v", sub), "smooth_delta_deg": mean("smooth_delta_deg", sub),
            "steer_usage": mean("steer_usage", sub),
        }
        if "success_calle" in sub[0]:
            kc = sum(r["success_calle"] for r in feas)
            s["success_calle_rate_feasible"] = kc / len(feas) if feas else None
            s["success_calle_ci95_feasible"] = wilson(kc, len(feas)) if feas else None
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
    calle = any("success_calle_rate_feasible" in s for s in summary.values())
    lines += ["", "| Regimen | Exito en factibles | ...con 5 tramos o menos | Aciertos en inviables |"
              + (" Exito siguiendo por la calle |" if calle else ""), "|---|---|---|---|" + ("---|" if calle else "")]
    for reg, s in summary.items():
        lines.append(
            f"| {REGIME_NAMES[reg]} | {fmt_pct(s['success_rate_feasible'])} | {fmt_pct(s['success_rate_feasible_seg5'])} "
            f"| {s['success_in_infeasible']} |"
            + (f" {fmt_pct(s.get('success_calle_rate_feasible'), s.get('success_calle_ci95_feasible'))} |" if calle else ""))
    return "\n".join(lines) + "\n"


def make_policy(args, env):
    """(politica obs -> accion, carpeta de salida) segun --model."""
    if args.model.startswith("clasico:"):
        # linea base clasica: Hybrid A* + seguidor (experiments/07_benchmark/clasico.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/07_benchmark"))
        import clasico

        vehicle = args.model.split(":", 1)[1]
        return clasico.make_policy(env, vehicle=vehicle), Path(args.outdir or f"runs/clasico_{vehicle}")
    if args.model.startswith("hibrido:"):
        # clasico + politica aprendida (experiments/09_hibrido/hibrido.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/09_hibrido"))
        import hibrido

        spec = args.model.split(":", 1)[1]
        pol = hibrido.make_policy(env, spec)
        parts = spec.split(":")
        tag = "_".join([parts[0]] + [p.split("=")[0] for p in parts[2:]])
        return pol, Path(args.outdir or Path(parts[1]).parent / f"hibrido_{tag}")
    if args.model.startswith(("escudo:", "mppi:", "parada:")):
        # modelo del mundo latente (experiments/04_modelo_mundo_latente): escudo o alarma de parada sobre
        # F_pert, o MPPI
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/04_modelo_mundo_latente"))
        kind, spec = args.model.split(":", 1)
        mod = __import__(kind)
        parts = spec.split(":")
        tag = "_".join([kind] + [p.replace("=", "") for p in parts if "=" in p])
        return mod.make_policy(env, spec), Path(args.outdir or Path(parts[0]).parent / tag)
    if args.model.startswith("rollout:"):
        # F_pert (u oraculo E_pert) que imagina antes de actuar con el simulador nominal (experiments/10_rollout)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/10_rollout"))
        import rollout

        spec = args.model.split(":", 1)[1]
        parts = spec.split(":")
        tag = "_".join(["rollout"] + [p.replace("=", "") for p in parts[1:]])
        return rollout.make_policy(env, spec), Path(args.outdir or Path(parts[0]).parent / tag)
    if args.model.startswith("latente:"):
        # modelo del mundo latente con valor entrenado en MuJoCo (experiments/21_latente)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/21_latente"))
        import latente

        spec = args.model.split(":", 1)[1]
        return latente.make_policy(env, spec), Path(args.outdir or Path(spec.split(":")[0]).parent / "examen")
    if args.model.startswith("sinpol"):
        # el planificador del experimento 10 con candidatas clasicas en lugar de politicas aprendidas
        # (experiments/14_cimientos/sin_politicas.py)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/14_cimientos"))
        import sin_politicas

        spec = args.model.split(":", 1)[1] if ":" in args.model else ""
        return sin_politicas.make_policy(env, spec), Path(args.outdir or "runs/sinpol")
    if args.model.startswith("destilado:"):
        # el planificador del experimento 10 destilado en una sola red (experiments/12_destilado)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/12_destilado"))
        import destilado

        spec = args.model.split(":", 1)[1]
        parts = spec.split(":")
        tag = "_".join(["destilado"] + [p.replace("=", "") for p in parts[1:]])
        return destilado.make_policy(env, spec), Path(args.outdir or Path(parts[0]).parent / tag)
    if args.model.startswith("ls:"):
        # oraculo E con el estimador clasico por minimos cuadrados en lugar del alumno
        from headland_rl.classical.identificacion import ClassicalEstimatorPolicy

        teacher = args.model.split(":", 1)[1]
        return (ClassicalEstimatorPolicy(teacher, env),
                Path(args.outdir or Path(teacher).parent / "estimador_clasico"))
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
    return policy, outdir


_W: dict = {}


def _worker_init(args) -> None:
    import torch

    torch.set_num_threads(1)  # varios procesos en pocos nucleos: un hilo de torch cada uno
    env = _build(args)
    _W["env"], _W["policy"], _W["calle"] = env, make_policy(args, env)[0], args.calle


def _worker_run(scen: dict) -> dict:
    return run_episode(_W["env"], _W["policy"], scen, _W["calle"])


def _build(args):
    cfg = load_config(args.config)
    if args.no_clip_privileged:
        cfg["clip_privileged"] = False
    extra = {"max_steps": args.max_steps} if args.max_steps else {}
    return build_env(cfg, unmodeled_level=args.unmodeled_level, sensor_level=args.sensor_level,
                     reservada_level=args.reservada_level, gps_level=args.gps_level, fisica=args.fisica,
                     terreno_level=args.terreno_level, terreno_rango=None, sensor_rango=None,
                     terreno_familia=args.terreno_familia, **extra)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ruta .zip de SB3, alumno .pt, 'random', 'clasico:real|nominal' (Hybrid A* + "
                    "seguidor) o 'ls:<oraculo .zip>' (oraculo con estimador clasico)")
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
    ap.add_argument("--gps-level", type=float, default=0.0,
                    help="errores de localizacion que duran: sesgo, saltos y retardo (1 = NOMINAL_GPS de "
                         "envs/reservada.py; experimento 14)")
    ap.add_argument("--sensor-level", type=float, default=0.0,
                    help="ruido de los sensores (1 = NOMINAL_SENSOR de envs/reservada.py)")
    ap.add_argument("--fisica", default="bicicleta", choices=["bicicleta", "mujoco"],
                    help="motor que mueve el vehiculo: el modelo de siempre o MuJoCo (experimento 20)")
    ap.add_argument("--terreno-level", type=float, default=0.0,
                    help="con --fisica mujoco: 0 = firme y llano, 1 = campo, 2 = campo dificil")
    ap.add_argument("--terreno-familia", default="campo", choices=["campo", "barro", "ladera"],
                    help="con --fisica mujoco: campo = los terrenos de siempre (--terreno-level); barro y ladera = "
                         "terrenos que ningun entrenamiento ha visto (experimento 34)")
    ap.add_argument("--reservada-level", type=float, default=0.0,
                    help="dinamica reservada: ni el entrenamiento ni el filtro la conocen")
    ap.add_argument("--calle", type=float, default=0.0,
                    help="metros que debe avanzar calle adentro tras llegar (0 = no se comprueba)")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="pasos maximos por episodio (0 = los de la configuracion); p. ej. el doble con un "
                         "vehiculo que va a la mitad de velocidad")
    ap.add_argument("--no-clip-privileged", action="store_true",
                    help="el oraculo recibe los parametros sin recortar fuera de los rangos de entrenamiento")
    ap.add_argument("--workers", type=int, default=1,
                    help="procesos en paralelo (util para la linea base clasica, que planifica)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # la consola de Windows no imprime "δ" en cp1252

    data = json.load(open(args.eval_set, encoding="utf-8"))
    env = _build(args)
    policy, outdir = make_policy(args, env)
    outdir = outdir / f"exam_{Path(args.eval_set).stem}"
    outdir.mkdir(parents=True, exist_ok=True)

    rows = []
    if args.workers > 1:
        import multiprocessing as mp

        # spawn y no fork: el proceso principal ya cargo torch (con sus hilos) y un fork puede
        # heredar un cerrojo tomado y bloquear a los trabajadores para siempre (paso en el CESGA)
        with mp.get_context("spawn").Pool(args.workers, initializer=_worker_init, initargs=(args,)) as pool:
            for k, r in enumerate(pool.imap(_worker_run, data["scenarios"]), start=1):
                rows.append(r)
                if k % 50 == 0:
                    print(f"  {k}/{len(data['scenarios'])}", flush=True)
    else:
        for k, scen in enumerate(data["scenarios"], start=1):
            rows.append(run_episode(env, policy, scen, args.calle))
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
            "reservada_level": args.reservada_level, "calle": args.calle, "fisica": args.fisica,
            "terreno_level": args.terreno_level, "terreno_familia": args.terreno_familia,
            "clip_privileged": not args.no_clip_privileged}
    with open(outdir / "summary.json", "w") as f:
        json.dump({"meta": meta, "regimes": summary}, f, indent=1)
    md = to_markdown(summary, args.model, args.eval_set)
    (outdir / "summary.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"-> {outdir}")


if __name__ == "__main__":
    main()
