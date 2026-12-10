"""Construye el conjunto fijo de escenarios del examen (5 regimenes del protocolo).

Cada escenario guarda los parametros del cultivo y del vehiculo, la pose de
salida (con su ruido ya muestreado) y si es factible segun el planificador
Hybrid A*. Todas las condiciones (A-F y el baseline clasico) se examinan sobre
este mismo archivo, asi que las diferencias se deben al metodo y no al azar.

Se descartan (y se cuentan) los escenarios en los que el vehiculo ya empieza
en colision: con calles estrechas la huella del Twizy no cabe en la calle.

Factible = el planificador encuentra una maniobra de como mucho
`--max-segments` tramos (5 por defecto, decision v0). Sin limite casi todo es
factible a base de maniobrar adelante y atras (10 tramos con una cabecera de
1.5 m), lo que no es aceptable para un vehiculo agricola.

Uso:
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
    """Etiqueta de factibilidad de un escenario (se ejecuta en un proceso aparte)."""
    i, params, start, max_exp, max_segments = task
    p = EpisodeParams(vehicle=VehicleParams(**params["vehicle"]), crop=CropParams(**params["crop"]))
    t0 = time.perf_counter()
    poses, n = plan(p, start=np.array(start), max_exp=max_exp, max_segments=max_segments)
    out = {
        "feasible": poses is not None,
        # agotar el presupuesto sin cerrar la busqueda no es una prueba de inviabilidad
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
    ap.add_argument("--n", type=int, default=60, help="escenarios por regimen ID/OOD")
    ap.add_argument("--n-edge", type=int, default=40, help="escenarios de frontera de factibilidad")
    ap.add_argument("--n-nominal", type=int, default=20, help="escenarios de diagnostico nominal")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-exp", type=int, default=150_000, help="presupuesto del planificador")
    ap.add_argument("--max-segments", type=int, default=5,
                    help="tramos maximos de una maniobra aceptable (decision v0)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mirror-frac", type=float, default=0.0,
                    help="fraccion de escenarios con giro a izquierdas (campo `mirror`; 0 = como eval_set_v1)")
    ap.add_argument("--out", default="data/eval/eval_set_v1.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    # azar aparte para el lado del giro: no altera el muestreo de los escenarios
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
                # giro a izquierdas: el mundo real es el reflejo (x -> -x) de este escenario
                "mirror": bool(rng_m.random() < args.mirror_frac),
            })

    print(f"{len(scenarios)} escenarios; descartados por empezar en colision: {rejected}")
    t0 = time.time()
    tasks = [(s["id"], s["params"], s["start"], args.max_exp, args.max_segments) for s in scenarios]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for k, (i, lab) in enumerate(ex.map(_label, tasks, chunksize=1), start=1):
            scenarios[i].update(lab)
            if k % 20 == 0 or k == len(tasks):
                print(f"  etiquetados {k}/{len(tasks)} ({time.time() - t0:.0f} s)")

    summary = {}
    for regime in EvalRegime:
        sub = [s for s in scenarios if s["regime"] == regime.value]
        summary[regime.value] = {
            "n": len(sub),
            "feasible": sum(s["feasible"] for s in sub),
            "infeasible_exhaustive": sum((not s["feasible"]) and s["label_exhaustive"] for s in sub),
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
    print(f"-> {out} ({time.time() - t0:.0f} s etiquetando)")


if __name__ == "__main__":
    main()
