"""Biblioteca de escenarios de entrenamiento con su camino guia (pasos B-F).

El backplay necesita una referencia del planificador para cada escenario, y
planificar en cada episodio es inviable (0.2-40 s por escenario). Se
precalcula una biblioteca: escenarios muestreados con el modo de
aleatorizacion de la condicion (geometry / dynamics / joint), su pose de
salida con ruido y la maniobra Hybrid A* (como mucho `--max-segments` tramos).
El entorno elige un escenario de la biblioteca en cada episodio.

Solo se guardan los escenarios factibles (sin referencia no hay backplay) y se
descartan los que empiezan en colision; ambos se cuentan. La semilla es
distinta de la del conjunto de examen para que no compartan escenarios.

Con `--angulo-max A` el fin de calle es oblicuo (experimento 13): el angulo de cada escenario se sortea entre
-A y +A grados (CropParams.end_angle_deg) y el camino guia se planifica con las filas escalonadas.

Experimento 28: `--borde` muestrea la esquina dificil de los rangos de entrenamiento (cabecera estrecha, vehiculo
largo y con poco giro: el muestreo de la familia `feasibility_edge` del examen, con otra semilla) e `--inviables`
guarda tambien los escenarios sin maniobra conocida, con el camino guia vacio y "feasible": false. `--unir A B`
junta dos bibliotecas ya hechas en `--out`.

Uso:
  uv run python scripts/build_scenario_library.py --mode geometry --n 2000
  -> data/libraries/geometry_v1.npz
  uv run python scripts/build_scenario_library.py --mode joint --n 3000 --seed 3 --angulo-max 35 \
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


def _plan(task: tuple[int, dict, list[float], int, int]):
    i, params, start, max_exp, max_segments = task
    p = EpisodeParams(vehicle=VehicleParams(**params["vehicle"]), crop=CropParams(**params["crop"]))
    poses, n = plan(p, start=np.array(start), max_exp=max_exp, max_segments=max_segments)
    return i, poses, n


def unir(rutas: list[str], out: str) -> None:
    """Junta dos bibliotecas (escenarios y caminos guia, en orden)."""
    ds = [np.load(r) for r in rutas]
    scen = [s for d in ds for s in json.loads(str(d["scenarios"]))]
    lens = np.concatenate([np.diff(d["offsets"]) for d in ds])
    meta = {"unidas": rutas, "partes": [json.loads(str(d["meta"])) for d in ds], "n_kept": len(scen),
            "n_sin_camino": int((lens == 0).sum())}
    np.savez_compressed(out, poses=np.concatenate([d["poses"] for d in ds]),
                        offsets=np.concatenate([[0], np.cumsum(lens)]), scenarios=np.array(json.dumps(scen)),
                        meta=np.array(json.dumps(meta)))
    print(json.dumps({k: v for k, v in meta.items() if k != "partes"}), "->", out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["geometry", "dynamics", "joint"], default="joint")
    ap.add_argument("--n", type=int, default=2000, help="escenarios a muestrear (antes de filtrar)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-exp", type=int, default=150_000)
    ap.add_argument("--max-segments", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--angulo-max", type=float, default=0.0,
                    help="fin de calle oblicuo: el angulo se sortea entre -A y +A grados (0 = perpendicular)")
    ap.add_argument("--min-segments", type=int, default=0,
                    help="guardar solo los escenarios cuya referencia tiene al menos estos tramos (experimento 17: "
                         "biblioteca de maniobras largas)")
    ap.add_argument("--calles-max", type=int, default=0,
                    help="si > 0, calles saltadas entre 1 y este numero (experimento 23; por defecto, 1-4)")
    ap.add_argument("--borde", action="store_true",
                    help="muestrear la esquina dificil de los rangos de entrenamiento (experimento 28)")
    ap.add_argument("--inviables", action="store_true",
                    help="guardar tambien los escenarios sin maniobra conocida, sin camino guia (experimento 28)")
    ap.add_argument("--unir", nargs=2, default=None, help="juntar dos bibliotecas ya hechas en --out")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.unir:
        unir(args.unir, args.out)
        return
    rng = np.random.default_rng(args.seed)
    fixed_v, fixed_c, ranges, noise = VehicleParams(), CropParams(), DomainRanges(), InitNoise()
    if args.angulo_max > 0:
        ranges.end_angle_deg = (-args.angulo_max, args.angulo_max)
    if args.calles_max > 0:
        ranges.n_lanes = (1, args.calles_max)
    cands, rejected = [], 0
    while len(cands) < args.n:
        if args.borde:
            p = sample_eval_params(EvalRegime.FEASIBILITY_EDGE, rng, fixed_v, fixed_c, ranges)
        else:
            p = sample_episode_params(DRMode(args.mode), rng, fixed_v, fixed_c, ranges)
        s0 = start_pose(p)
        if args.mode in ("geometry", "joint"):
            # el desvio de salida es parte de la variacion geometrica (paso B), no
            # de la del vehiculo: en C la pose de salida es la nominal, como en el entorno
            s0 = s0 + np.array([
                rng.normal(0, noise.x_std),
                rng.normal(0, noise.y_std),
                math.radians(rng.normal(0, noise.theta_std_deg)),
            ])
        if check_footprint_collision(*s0, p)[0]:
            rejected += 1
            continue
        cands.append({"params": {"vehicle": asdict(p.vehicle), "crop": asdict(p.crop)},
                      "start": [float(v) for v in s0]})
    print(f"{len(cands)} candidatos; descartados por empezar en colision: {rejected}", flush=True)

    t0 = time.time()
    refs: dict[int, np.ndarray] = {}
    infeasible = 0
    tasks = [(i, c["params"], c["start"], args.max_exp, args.max_segments) for i, c in enumerate(cands)]
    # Por bloques guardados en disco: si se corta, al relanzar con los mismos
    # argumentos se saltan los bloques ya planificados (el muestreo es determinista).
    out = Path(args.out or f"data/libraries/{args.mode}_v1.npz")
    cache = out.parent / f"{out.stem}_bloques"
    cache.mkdir(parents=True, exist_ok=True)
    block = 200
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for b0 in range(0, len(tasks), block):
            fb = cache / f"bloque_{b0:05d}.npz"
            if not fb.exists():
                res = list(ex.map(_plan, tasks[b0:b0 + block], chunksize=1))
                ids = np.array([i for i, poses, _ in res if poses is not None], dtype=int)
                lens = np.array([len(poses) for _, poses, _ in res if poses is not None], dtype=int)
                cat = [poses.astype(np.float32) for _, poses, _ in res if poses is not None]
                np.savez(cache / "tmp.npz", ids=ids, lens=lens,
                         poses=np.concatenate(cat) if cat else np.zeros((0, 3), np.float32),
                         n=np.array(len(res)))
                (cache / "tmp.npz").replace(fb)
            d = np.load(fb)
            for i, a in zip(d["ids"], np.split(d["poses"], np.cumsum(d["lens"])[:-1])):
                refs[int(i)] = a
            infeasible += int(d["n"]) - len(d["ids"])
            print(f"  planificados {min(b0 + block, len(tasks))}/{len(tasks)} "
                  f"({time.time() - t0:.0f} s, {infeasible} inviables)", flush=True)

    n_feasible = len(refs)
    if args.inviables:  # sin maniobra conocida: camino guia vacio
        for i in range(len(cands)):
            if i not in refs:
                refs[i] = np.zeros((0, 3), np.float32)
                cands[i]["feasible"] = False
    keep = sorted(refs)
    if args.min_segments > 0:
        keep = [i for i in keep if len(refs[i]) and count_segments(refs[i]) >= args.min_segments]
    scen = [cands[i] for i in keep]
    for s, i in zip(scen, keep):
        s["ref_segments"] = count_segments(refs[i]) if len(refs[i]) else 0
        s["ref_length_m"] = round(len(refs[i]) * 0.1, 2)
    lengths = np.array([len(refs[i]) for i in keep])
    meta = {"mode": args.mode, "seed": args.seed, "max_segments": args.max_segments,
            "n_sampled": len(cands), "n_feasible": n_feasible, "n_infeasible": infeasible,
            "min_segments": args.min_segments, "n_kept": len(keep),
            "rejected_start_collision": rejected, "angulo_max": args.angulo_max,
            "borde": bool(args.borde), "inviables": bool(args.inviables)}
    np.savez_compressed(
        out,
        poses=np.concatenate([refs[i] for i in keep]),
        offsets=np.concatenate([[0], np.cumsum(lengths)]),
        scenarios=np.array(json.dumps(scen)),
        meta=np.array(json.dumps(meta)),
    )
    seg = np.bincount([s["ref_segments"] for s in scen])
    print(json.dumps(meta, indent=1))
    print("tramos de la referencia:", {k: int(v) for k, v in enumerate(seg) if v})
    if args.angulo_max > 0:
        ang = np.array([s["params"]["crop"]["end_angle_deg"] for s in scen])
        todos = np.array([c["params"]["crop"]["end_angle_deg"] for c in cands])
        cortes = np.linspace(-args.angulo_max, args.angulo_max, 8)
        print("posibles por angulo:", {f"{a:+.0f}..{b:+.0f}": f"{int(((ang >= a) & (ang < b)).sum())}/"
                                       f"{int(((todos >= a) & (todos < b)).sum())}"
                                       for a, b in zip(cortes[:-1], cortes[1:])})
    print(f"-> {out} ({time.time() - t0:.0f} s planificando)")


if __name__ == "__main__":
    main()
