"""Elige la alarma de parada (riesgo, h, paciencia) con la biblioteca de ENTRENAMIENTO, nunca con el examen.

Compara, escenario a escenario, F_pert con alarma (runs/mundo/parada_calib/r<x>_h<h>_p<k>/seed_<s>/) con
F_pert solo (runs/mundo/calibracion/riesgo_1.0/seed_<s>/, el escudo sin intervenir), 400 escenarios a nivel
0,5. Regla fijada antes de examinar: entre las alarmas que interrumpen como mucho el 5 % de las maniobras
que F_pert completa, la que evita mas choques. Escribe runs/mundo/parada.txt ("riesgo h paciencia", o
"ninguna").

  uv run python experiments/04_modelo_mundo_latente/elegir_parada.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT / "runs/mundo/parada_calib"
BASE = ROOT / "runs/mundo/calibracion/riesgo_1.0"
MAX_INNECESARIAS = 0.05


def load(p: Path) -> dict[int, dict]:
    with open(p / "exam_selector_lib_v1/episodes.csv", newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def compare(base: dict, alarm: dict) -> dict:
    ok = [i for i, r in base.items() if r["success"] == "1"]
    col = [i for i, r in base.items() if r["collided"] == "1"]
    # innecesaria: F_pert solo completaba la maniobra y con la alarma no (parar ya en la meta no cuenta)
    cut = [alarm[i]["trigger"] != "" and alarm[i]["success"] == "0" for i in ok]
    return {"innecesarias": np.mean(cut) if ok else 0.0,
            "evitados": np.mean([alarm[i]["collided"] == "0" for i in col]) if col else 0.0,
            "exito": np.mean([int(r["success"]) for r in alarm.values()]),
            "choques": np.mean([int(r["collided"]) for r in alarm.values()]),
            "paradas": np.mean([r["trigger"] != "" for r in alarm.values()])}


def main() -> None:
    res = {}
    for d in sorted(CAL.glob("r*_h*_p*")):
        r, h, k = d.name.split("_")
        stats = [compare(load(BASE / s.name), load(s)) for s in sorted(d.glob("seed_*"))
                 if (s / "exam_selector_lib_v1/episodes.csv").exists() and (BASE / s.name).exists()]
        if stats:
            res[(float(r[1:]), int(h[1:]), int(k[1:]))] = {key: float(np.mean([x[key] for x in stats]))
                                                            for key in stats[0]} | {"n": len(stats)}
    base = [load(BASE / f"seed_{s}") for s in range(3) if (BASE / f"seed_{s}").exists()]
    print(f"F_pert solo: exito {np.mean([np.mean([int(r['success']) for r in b.values()]) for b in base]):.1%}, "
          f"choques {np.mean([np.mean([int(r['collided']) for r in b.values()]) for b in base]):.1%}")
    for (r, h, k), v in sorted(res.items()):
        print(f"riesgo {r:<7g} h {h:2d} paciencia {k}: paradas innecesarias {v['innecesarias']:.1%}, "
              f"choques evitados {v['evitados']:.1%} | exito {v['exito']:.1%}, choques {v['choques']:.1%}, "
              f"paradas {v['paradas']:.1%} (n={v['n']})")
    ok = {c: v for c, v in res.items() if v["innecesarias"] <= MAX_INNECESARIAS}
    out = ROOT / "runs/mundo/parada.txt"
    if not ok:
        out.write_text("ninguna\n")
        print(f"-> ninguna alarma interrumpe <= {MAX_INNECESARIAS:.0%} de las maniobras buenas")
        return
    best = max(ok, key=lambda c: (ok[c]["evitados"], -ok[c]["innecesarias"]))
    out.write_text(f"{best[0]:g} {best[1]} {best[2]}\n")
    print(f"-> elegida: riesgo {best[0]:g}, h {best[1]}, paciencia {best[2]}")


if __name__ == "__main__":
    main()
