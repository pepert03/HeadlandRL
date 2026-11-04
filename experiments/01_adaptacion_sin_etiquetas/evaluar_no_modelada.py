"""Robustez a dinamica no modelada: exito por modelo y nivel de perturbacion.

Cada escenario factible del examen (regimen id por defecto) se repite con una
perturbacion muestreada con semilla fija (la misma para todos los modelos).

  uv run python experiments/01_adaptacion_sin_etiquetas/evaluar_no_modelada.py \
      --models E=runs/E/seed_0/best_model.zip F=runs/F/seed_0/student_best.pt --levels 0 0.5 1
  -> experiments/01_adaptacion_sin_etiquetas/resultados/robustez.{csv,md}
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from comun import ROOT, build_env, load_config, load_policy, run, scenarios, wilson  # noqa: E402
from headland_rl.envs.unmodeled import sample_unmodeled  # noqa: E402

# configuracion del entorno de cada tipo de modelo (observacion que espera)
CONFIGS = {"E": "configs/train_E.yaml", "F": "configs/train_F.yaml", "Fj": "configs/train_F_jepa.yaml",
           "D": "configs/train_D.yaml", "Dh": "configs/train_D_hist.yaml", "B": "configs/train_B.yaml",
           "C": "configs/train_C.yaml", "Dpert": "configs/train_D_pert.yaml", "Epert": "configs/train_E_pert.yaml",
           "Elat": "configs/train_E_lat.yaml", "Flat": "configs/train_F_lat.yaml", "Flatj": "configs/train_F_lat_jepa.yaml",
           "Fpert": "configs/train_F_pert.yaml", "Fpertj": "configs/train_F_pert_jepa.yaml",
           "Elats": "configs/train_E_lat_sep.yaml", "Flats": "configs/train_F_lat_sep.yaml",
           "Flatsj": "configs/train_F_lat_sep_jepa.yaml"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="nombre=ruta (nombre en CONFIGS o nombre:config=ruta)")
    ap.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--regimes", nargs="+", default=["id"])
    ap.add_argument("--repeats", type=int, default=2, help="perturbaciones distintas por escenario")
    ap.add_argument("--limit", type=int, default=None, help="escenarios como mucho (pruebas)")
    ap.add_argument("--out", default=str(HERE / "resultados"))
    args = ap.parse_args()

    scen = scenarios(args.regimes)[: args.limit]
    rows = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        cfg_path = CONFIGS.get(name.split(":")[0], name.split(":")[-1])
        env = build_env(load_config(str(ROOT / cfg_path)))
        policy = load_policy(path)
        for level in args.levels:
            for r in range(args.repeats):
                for s in scen:
                    rng = np.random.default_rng(1_000_003 * r + s["id"])
                    un = sample_unmodeled(rng, level)
                    res = run(env, policy, s, {"unmodeled": un})
                    rows.append({"model": name, "level": level, "repeat": r, **res, **un.as_dict()})
            k = sum(x["success"] for x in rows if x["model"] == name and x["level"] == level)
            n = sum(1 for x in rows if x["model"] == name and x["level"] == level)
            lo, hi = wilson(k, n)
            print(f"{name:6s} nivel {level:.1f}: exito {k / n:.2%} [{lo:.0%}-{hi:.0%}] (n={n})", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "robustez.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = list(dict.fromkeys(r["model"] for r in rows))
    md = ["| Modelo | " + " | ".join(f"nivel {lv:g}" for lv in args.levels) + " |",
          "|---|" + "---|" * len(args.levels)]
    for n_ in names:
        cells = []
        for lv in args.levels:
            sub = [x["success"] for x in rows if x["model"] == n_ and x["level"] == lv]
            cells.append(f"{100 * np.mean(sub):.0f} %")
        md.append(f"| {n_} | " + " | ".join(cells) + " |")
    (out / "robustez.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
