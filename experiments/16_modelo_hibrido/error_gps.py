"""Que error de localizacion habia en cada episodio y si explica los choques (experimento 16, parte D).

  uv run python experiments/16_modelo_hibrido/error_gps.py [--modelo octava] [--examen dev_set_v2]

No ejecuta ningun episodio. El error de GPS de cada escenario sale de su semilla (HeadlandTurnEnv:
default_rng([id, 303]), un sorteo del sesgo al empezar y despues, en cada paso, el sesgo y los saltos), asi que se
puede reconstruir paso a paso sabiendo cuanto duro el episodio. Compara los episodios que acabaron en choque con
los demas: si habia un salto activo al final y cuanto valia el error de posicion. Es descriptivo.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from headland_rl.envs.reservada import NOMINAL_GPS  # noqa: E402

_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

NIVEL = {"gps": 1.0, "gps_ambas": 1.0, "gps2": 2.0}
DT = 0.1


def errores(semilla: int, pasos: int, nivel: float) -> tuple[np.ndarray, np.ndarray]:
    """Sesgo y salto de posicion (pasos + 1, 2) de un episodio, con el mismo azar que el entorno."""
    g = NOMINAL_GPS.scaled(nivel)
    rng = np.random.default_rng([int(semilla), 303])
    bias = g.bias_std * rng.normal(size=2)
    jump, left = np.zeros(2), 0
    a = math.exp(-DT / g.bias_tau)
    B, J = [], []
    for _ in range(pasos + 1):  # una medida al empezar y otra tras cada paso
        bias = a * bias + g.bias_std * math.sqrt(1.0 - a * a) * rng.normal(size=2)
        if left > 0:
            left -= 1
            if left == 0:
                jump = np.zeros(2)
        elif rng.random() < g.jump_rate * DT:
            jump = g.jump_std * rng.normal(size=2)
            left = max(int(round(g.jump_dur / DT)), 1)
        B.append(bias.copy())
        J.append(jump.copy())
    return np.array(B), np.array(J)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/modelo16")
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--modelo", default="octava")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"`{args.modelo}` en `{args.examen}`. Últimos 3 s de cada episodio.\n")
    print("| Condición | Episodios | Acaban en choque | Con un salto en los últimos 3 s | Choques entre los que tienen "
          "salto | Choques entre los que no | Error de posición al final, choques (mediana) | Los demás (mediana) | "
          "Sesgo al final, choques | Los demás |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c, nivel in NIVEL.items():
        f = ROOT / args.raiz / args.modelo / c / f"exam_{args.examen}" / "episodes.csv"
        if not f.exists():
            continue
        ep = A.leer(f)
        filas = []
        for i, r in ep.items():
            pasos = max(int(round(float(r["time_s"]) / DT)), 1)
            B, J = errores(i, pasos, nivel)
            fin = slice(max(pasos - 30, 0), pasos + 1)
            salto = bool(np.abs(J[fin]).sum() > 0)
            err = float(np.hypot(*(B[fin] + J[fin]).T).max())
            filas.append((int(r["collided"]), salto, err, float(np.hypot(*B[-1]))))
        F = np.array(filas, float)
        ch, sal = F[:, 0] == 1, F[:, 1] == 1
        med = lambda m, k: float(np.median(F[m, k])) if m.any() else float("nan")  # noqa: E731
        print(f"| {c} | {len(F)} | {int(ch.sum())} | {int(sal.sum())} ({100 * sal.mean():.0f} %) | "
              f"{int((ch & sal).sum())} de {int(sal.sum())} ({100 * (ch & sal).sum() / max(sal.sum(), 1):.1f} %) | "
              f"{int((ch & ~sal).sum())} de {int((~sal).sum())} ({100 * (ch & ~sal).sum() / max((~sal).sum(), 1):.1f} %) | "
              f"{100 * med(ch, 2):.1f} cm | {100 * med(~ch, 2):.1f} cm | {100 * med(ch, 3):.1f} cm | {100 * med(~ch, 3):.1f} cm |")


if __name__ == "__main__":
    main()
