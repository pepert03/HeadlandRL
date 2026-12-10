"""Que efectos de la dinamica reservada explican el margen del techo (experimento 16, parte A).

  uv run python experiments/16_modelo_hibrido/por_efecto.py [--cond reservada2] [--nivel 2.0]

No ejecuta ningun episodio. La dinamica reservada de cada escenario se sortea con la semilla del escenario
(HeadlandTurnEnv.reset: default_rng([id, 101]) y sample_reserved), asi que se puede reconstruir que efectos tenia
activos cada uno. Para cada efecto: en los escenarios donde esta activo y donde no, cuanto completa y choca la
octava, cuanto el techo, y cuantos escenarios gana el techo. Es descriptivo: no entra en ningun criterio.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from headland_rl.envs.reservada import RESERVED_NAMES, sample_reserved  # noqa: E402

_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_reserva/analizar.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

NOMBRE = {"steer_offset_deg": "Ruedas descentradas", "steer_rate_deg_s": "Volante con velocidad limitada",
          "steer_asym": "Tope de giro más corto a un lado", "speed_gain": "Avanza más de lo que marcan las ruedas",
          "drift_mps": "Deriva lateral", "yaw_noise_dps": "Sacudidas del rumbo"}
CORRIGE_HOY = {"steer_offset_deg": "sí", "steer_rate_deg_s": "no", "steer_asym": "no", "speed_gain": "sí",
               "drift_mps": "sí", "yaw_noise_dps": "no (es azar)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/modelo16")
    ap.add_argument("--examen", default="dev_set_v2")
    ap.add_argument("--cond", default="reservada2")
    ap.add_argument("--nivel", type=float, default=2.0)
    ap.add_argument("--ref", default="octava")
    ap.add_argument("--modelo", default="techo")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    a = A.leer(ROOT / args.raiz / args.modelo / args.cond / f"exam_{args.examen}" / "episodes.csv")
    b = A.leer(ROOT / args.raiz / args.ref / args.cond / f"exam_{args.examen}" / "episodes.csv")
    activo = {}
    for i in b:
        rs = sample_reserved(np.random.default_rng([int(i), 101]), args.nivel)
        activo[i] = {n: getattr(rs, n) != 0 for n in RESERVED_NAMES}
    pos = [i for i in b if A.pos(b[i])]
    print(f"`{args.cond}` en `{args.examen}` ({len(pos)} posibles de {len(b)}); `{args.modelo}` frente a `{args.ref}`\n")
    print(f"| Efecto | La corrección de hoy lo cubre | Activo | Escenarios posibles | `{args.ref}` completa | "
          f"`{args.modelo}` completa | Diferencia | `{args.ref}` choca | `{args.modelo}` choca |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in RESERVED_NAMES:
        for on in (True, False):
            ids = [i for i in pos if activo[i][n] == on]
            tod = [i for i in b if activo[i][n] == on]
            f = lambda d, col, s: 100 * sum(int(d[i][col]) for i in s) / max(len(s), 1)  # noqa: E731
            print(f"| {NOMBRE[n]} | {CORRIGE_HOY[n]} | {'sí' if on else 'no'} | {len(ids)} | {f(b, 'success', ids):.1f} % | "
                  f"{f(a, 'success', ids):.1f} % | {f(a, 'success', ids) - f(b, 'success', ids):+.1f} | "
                  f"{f(b, 'collided', tod):.1f} % | {f(a, 'collided', tod):.1f} % |")
    # regresion lineal del resultado de la referencia sobre los 6 efectos (probabilidad lineal, solo descriptiva)
    X = np.array([[1.0] + [float(activo[i][n]) for n in RESERVED_NAMES] for i in pos])
    for nombre, d, col, s in ((f"completar ({args.ref})", b, "success", pos), (f"completar ({args.modelo})", a, "success", pos)):
        y = np.array([float(d[i][col]) for i in s])
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        print(f"\nEfecto de cada uno sobre {nombre}, en puntos, con los demás fijos: "
              + "; ".join(f"{NOMBRE[n]}: {100 * w[k + 1]:+.1f}" for k, n in enumerate(RESERVED_NAMES)))
    Xt = np.array([[1.0] + [float(activo[i][n]) for n in RESERVED_NAMES] for i in b])
    y = np.array([float(b[i]["collided"]) for i in b])
    w = np.linalg.lstsq(Xt, y, rcond=None)[0]
    print(f"\nEfecto de cada uno sobre chocar ({args.ref}), en puntos: "
          + "; ".join(f"{NOMBRE[n]}: {100 * w[k + 1]:+.1f}" for k, n in enumerate(RESERVED_NAMES)))


if __name__ == "__main__":
    main()
