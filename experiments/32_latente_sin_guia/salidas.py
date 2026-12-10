"""Experimento 32: de donde salen los episodios que empiezan a mitad de maniobra, con y sin camino guia.

  uv run python experiments/32_latente_sin_guia/salidas.py --n 300

Compara las salidas a mitad del camino guia de Hybrid A* (las de siempre) con las que se consiguen conduciendo al
azar desde la meta (`salida_desde_meta` de experiments/21_latente/entrenar.py). Solo describe; no entrena nada.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "experiments/21_latente"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_lat_mj_c6e.yaml")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--fisica", default=None, help="por defecto, la de la configuracion (mujoco)")
    ap.add_argument("--biblioteca", default=None)
    args = ap.parse_args()

    from entrenar import Repetir, salida_desde_meta
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.geometry import pose_errors

    cfg = load_config(str(RAIZ / args.config))
    if args.biblioteca:
        cfg["scenario_library"] = args.biblioteca
    extra = {"fisica": args.fisica} if args.fisica else {}
    env = Repetir(build_env(cfg, seed=0, **extra), 5)
    b = env.unwrapped
    b.set_curriculum(1.0, 1.0)
    rng = np.random.default_rng(0)

    def resumen(nombre, filas, extra=""):
        f = np.array(filas)
        q = lambda v: "%.1f / %.1f / %.1f" % tuple(np.quantile(v, [0.1, 0.5, 0.9]))  # noqa: E731
        print(f"{nombre}: {len(f)} salidas{extra}")
        print(f"  distancia a la meta [m] (p10 / mediana / p90): {q(f[:, 0])}; como fraccion de la distancia de la "
              f"salida real: {q(f[:, 1])}")
        print(f"  error de rumbo respecto a la meta [grados]: {q(f[:, 2])}")
        print(f"  dentro de una calle (por debajo del fin de las filas): {100 * np.mean(f[:, 3]):.0f} %")

    def fila(pose):
        d, dth = pose_errors(pose, b._goal)
        d0 = pose_errors(b._library.get(b._scenario_idx)[1], b._goal)[0]
        return d, d / d0, np.degrees(dth), float(pose[1] < 0.0)

    # las de siempre: un punto al azar del camino guia
    b._frontier_p = 0.0
    guia = []
    for _ in range(args.n):
        env.reset()
        guia.append(fila(b._state[:3]))
    resumen("camino guia", guia)

    # las nuevas: conduciendo al azar desde la meta
    b._frontier_p = 1.0
    meta, n_none, t0 = [], 0, time.time()
    for _ in range(args.n):
        sem = salida_desde_meta(env, rng)
        if sem is None:
            n_none += 1
            continue
        env.reset(options={"scenario": sem[0], "start": sem[1]})
        meta.append(fila(b._state[:3]))
    seg = (time.time() - t0) / args.n
    resumen("desde la meta", meta, f" de {args.n} intentos ({n_none} no se alejaron de la meta); {seg * 1000:.0f} ms por intento")


if __name__ == "__main__":
    main()
