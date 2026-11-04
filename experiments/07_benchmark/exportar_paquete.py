"""Empaqueta lo necesario para reproducir el benchmark sin entrenar: conjunto de
examen, bibliotecas de escenarios, configuraciones y codigo del entorno.

  uv run python experiments/07_benchmark/exportar_paquete.py --out dist/headlandturn_benchmark.zip
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INCLUDE = [
    "data/eval/eval_set_v1.json",
    "data/libraries/geometry_v1.npz", "data/libraries/dynamics_v1.npz", "data/libraries/joint_v1.npz",
    "data/references/reference_A.npy",
    "configs", "src/headland_rl", "scripts/evaluate_regimes.py", "scripts/build_eval_set.py",
    "scripts/build_scenario_library.py", "experiments/07_benchmark", "experiments/comun.py",
    "pyproject.toml", "uv.lock", "README.md",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dist/headlandturn_benchmark.zip")
    ap.add_argument("--with-models", action="store_true", help="incluye runs/*/seed_*/best_model.zip y student*.pt")
    args = ap.parse_args()

    files = []
    for item in INCLUDE:
        p = ROOT / item
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts
                      and "resultados" not in f.parts]
        elif p.exists():
            files.append(p)
        else:
            print(f"  aviso: no existe {item}")
    if args.with_models:
        files += list((ROOT / "runs").glob("*/seed_*/best_model.zip"))
        files += list((ROOT / "runs").glob("*/seed_*/student_best.pt"))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.relative_to(ROOT))
        z.writestr("MANIFEST.json", json.dumps(sorted(str(f.relative_to(ROOT)) for f in files), indent=1))
    print(f"-> {out} ({len(files)} ficheros, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
