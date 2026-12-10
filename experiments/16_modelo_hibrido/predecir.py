"""Como predice la base aprendida lo que NO ha visto: la dinamica reservada del examen (experimento 16, parte B).

  uv run python experiments/16_modelo_hibrido/predecir.py --base runs/modelo16/base.npz [--nivel 2.0]

Conduce vehiculos con la dinamica reservada (nunca usada para entrenar) y, tras ver n pasos de cada uno, mide el
error al predecir el residuo de cada uno de los 40 pasos siguientes: sin correccion, con la correccion de hoy (las
7 funciones a mano) y con la base aprendida. Tambien, que fraccion de los pasos cae dentro del intervalo del 90 %
que da cada una. No usa ningun escenario del examen ni del conjunto de desarrollo: genera los suyos.
"""
from __future__ import annotations

import argparse
import functools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from base import REG, Base  # noqa: E402
from familia import Reservada, generar  # noqa: E402

NOMBRE = {"v": "Respuesta de la velocidad (m/s)", "d": "Respuesta del volante (rad)",
          "pos": "Desplazamiento (m)", "rumbo": "Giro (rad)"}
OBJ = 40


def evaluar(base: Base, d: dict, n: int) -> dict:
    """{regresion: (raiz del error cuadratico medio, cobertura del 90 %)} prediciendo los OBJ pasos tras los n vistos."""
    se = {r: 0.0 for r in REG}
    dentro = {r: 0.0 for r in REG}
    cuenta = {r: 0 for r in REG}
    for za, zk, Y, M in zip(d["za"], d["zk"], d["Y"], d["M"]):
        ok = np.flatnonzero(M)
        if len(ok) < n + OBJ:
            continue
        c, o = ok[:n], ok[n:n + OBJ]
        post = base.posterior(za[c].astype(float), zk[c].astype(float), Y[c].astype(float)) if n else \
            base.posterior(None, None, None)
        lon, lat, rum = base.f_cin(zk[o].astype(float))
        fa = base.f_act(za[o].astype(float))
        filas = {"pos": (np.concatenate([lon, lat]), np.concatenate([Y[o, 2], Y[o, 3]])), "rumbo": (rum, Y[o, 4]),
                 "v": (fa, Y[o, 0]), "d": (fa, Y[o, 1])}
        for r in REG:
            X, y = filas[r]
            w, A = post[r]
            if len(w):
                mu = X @ w
                var = base.sigma[r] ** 2 + (X * np.linalg.solve(A, X.T).T).sum(1)
            else:
                mu, var = np.zeros(len(y)), np.full(len(y), base.sigma[r] ** 2)
            se[r] += float(((y - mu) ** 2).sum())
            dentro[r] += float((np.abs(y - mu) < 1.645 * np.sqrt(var)).sum())
            cuenta[r] += len(y)
    return {r: (np.sqrt(se[r] / max(cuenta[r], 1)), dentro[r] / max(cuenta[r], 1)) for r in REG}


def main() -> None:
    from stable_baselines3 import PPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/modelo16/base.npz")
    ap.add_argument("--nivel", type=float, default=2.0)
    ap.add_argument("--escenarios", type=int, default=60)
    ap.add_argument("--copias", type=int, default=32)
    ap.add_argument("--semilla", type=int, default=77)
    ap.add_argument("--politicas", default="runs/E_pert/seed_{k}/best_model.zip")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    modelos = [PPO.load(ROOT / args.politicas.format(k=k), device="cpu") for k in range(10)
               if (ROOT / args.politicas.format(k=k)).exists()]
    d = generar(args.escenarios, args.copias, 250, args.semilla, modelos,
                gancho=functools.partial(Reservada, nivel=args.nivel))
    dt, vn = 0.1, 0.83
    hoy, base = Base.solo_mano(dt, vn), Base.cargar(ROOT / args.base, dt, vn)
    nada = Base(dt, vn, None)
    nada.prior = {"pos": np.full(4, 1e30), "rumbo": np.full(3, 1e30), "v": np.zeros(0), "d": np.zeros(0)}
    print(f"Dinámica reservada ×{args.nivel:g}: {len(d['M'])} vehículos, {int(d['M'].sum())} pasos. Error al predecir el "
          f"residuo de un paso (raíz del error cuadrático medio; entre paréntesis, pasos dentro del intervalo del 90 %)\n")
    print("| Pasos vistos | Residuo | Sin corrección | Corrección de hoy | Base aprendida |")
    print("|---|---|---|---|---|")
    for n in (0, 20, 80):
        e0, e1, e2 = evaluar(nada, d, n), evaluar(hoy, d, n), evaluar(base, d, n)
        for r in ("pos", "rumbo", "v", "d"):
            print(f"| {n} | {NOMBRE[r]} | {e0[r][0]:.3g} | {e1[r][0]:.3g} ({100 * e1[r][1]:.0f} %) | "
                  f"{e2[r][0]:.3g} ({100 * e2[r][1]:.0f} %) |")


if __name__ == "__main__":
    main()
