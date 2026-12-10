"""Examenes derivados de uno existente: lo que el simulador daba por fijo, cambiado SIN reentrenar nada.

Parte de un conjunto de examen (por defecto eval_set_v2) y cambia en todos sus escenarios:
  --x-margin M     paredes laterales a M metros de la maniobra (el simulador las pone a 2 m)
  --width W        anchura del vehiculo [m] (siempre 1,23 en los examenes)
  --overhang O     voladizos delantero y trasero [m] (siempre 0,315)
  --v-scale K      velocidad maxima, adelante y atras, multiplicada por K
  --angulo A       fin de calle oblicuo: las filas acaban escalonadas sobre una recta a A grados de la
                   perpendicular (A > 0: la calle de destino empieza mas adelante que la de salida)
  --angulo-max A   lo mismo, con un angulo distinto en cada escenario, sorteado entre -A y +A (--seed)
  --borde-max A    cabecera en cuna (experimento 30): el borde exterior de la cabecera deja de ser paralelo al
                   fin de calle y se desvia de el entre A/2 y A grados, hacia un lado u otro, sorteado en cada
                   escenario (CropParams.borde_angle_deg). A media maniobra la cabecera mide lo mismo

Por semejanza, un vehiculo K veces mas grande en un vinedo K veces mas grande y a la MISMA velocidad es el mismo
problema que el vehiculo original a 1/K de su velocidad (con K veces mas tiempo): eso es lo que prueba --v-scale
(el examen se pasa entonces con --max-steps escalado).

Si cambia la geometria (--relabel) se vuelve a decidir con Hybrid A* que escenarios son posibles. Los escenarios
en los que el vehiculo ya empieza chocando se descartan. Los identificadores se conservan, asi que cada escenario
se puede comparar con el original.

  uv run python scripts/derivar_examen.py --x-margin 6 --relabel --out data/eval/eval_set_v2_paredes6.json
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
    ap.add_argument("--angulo", type=float, default=None,
                    help="fin de calle oblicuo: angulo [grados] de la linea en la que acaban las filas (necesita --relabel)")
    ap.add_argument("--angulo-max", type=float, default=None, help="angulo sorteado en cada escenario entre -A y +A")
    ap.add_argument("--borde-max", type=float, default=None,
                    help="cabecera en cuna: el borde exterior se desvia del fin de calle entre A/2 y A grados")
    ap.add_argument("--seed", type=int, default=0, help="semilla de los sorteos (--angulo-max, --borde-max)")
    ap.add_argument("--relabel", action="store_true", help="volver a etiquetar que es posible (si cambia la geometria)")
    ap.add_argument("--max-exp", type=int, default=150_000)
    ap.add_argument("--max-segments", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import numpy as np

    d = json.load(open(args.base, encoding="utf-8"))
    rng = np.random.default_rng([args.seed, 30])
    out, fuera = [], 0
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
        if args.angulo is not None:
            c["end_angle_deg"] = args.angulo
        if args.angulo_max is not None:
            c["end_angle_deg"] = round(float(rng.uniform(-args.angulo_max, args.angulo_max)), 3)
        if args.borde_max is not None:
            desvio = float(rng.uniform(args.borde_max / 2.0, args.borde_max)) * (1 if rng.random() < 0.5 else -1)
            c["borde_angle_deg"] = round(c.get("end_angle_deg", 0.0) + desvio, 3)
        p = EpisodeParams(vehicle=VehicleParams(**v), crop=CropParams(**c))
        if check_footprint_collision(*s["start"], p)[0]:
            fuera += 1
            continue
        out.append(s)
    print(f"{len(out)} escenarios; descartados por empezar chocando: {fuera}", flush=True)

    t0 = time.time()
    if args.relabel:
        tareas = [(k, s["params"], s["start"], args.max_exp, args.max_segments) for k, s in enumerate(out)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for n, (k, lab) in enumerate(ex.map(_label, tareas, chunksize=1), start=1):
                antes = out[k]["feasible"]
                for campo in ("ref_length_m", "ref_segments"):
                    out[k].pop(campo, None)
                out[k].update(lab)
                out[k]["feasible_base"] = antes
                if n % 50 == 0 or n == len(tareas):
                    print(f"  etiquetados {n}/{len(tareas)} ({time.time() - t0:.0f} s)", flush=True)
    meta = dict(d["meta"])
    meta.update(version=Path(args.out).stem, base=args.base,
                cambios={k: v for k, v in (("x_margin", args.x_margin), ("width", args.width),
                                           ("overhang", args.overhang), ("v_scale", args.v_scale),
                                           ("angulo", args.angulo), ("angulo_max", args.angulo_max),
                                           ("borde_max", args.borde_max)) if v is not None},
                semilla_derivado=args.seed,
                relabel=args.relabel, descartados_por_empezar_chocando=fuera,
                posibles=sum(s["feasible"] for s in out),
                posibles_antes=sum(s.get("feasible_base", s["feasible"]) for s in out))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "scenarios": out}, f, indent=1)
    print(f"-> {args.out}: {len(out)} escenarios, {meta['posibles']} posibles (antes {meta['posibles_antes']}) "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
