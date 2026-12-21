"""Chooses the shield's risk threshold with the TRAINING library (never with the exam).

Reads runs/world/calibration/risk_<x>/seed_<s>/exam_selector_lib_v1/episodes.csv (F_pert + shield, level
0.5) and writes to runs/world/threshold.txt the threshold and horizon ("risk h") with the highest mean success.
risk=1 is F_pert without the shield.

  uv run python experiments/04_latent_world_model/choose_threshold.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE_SPEC = ROOT / "runs/world/calibration"


def main() -> None:
    results = {}
    for d in sorted(BASE_SPEC.glob("risk_*")):
        rates, cols, inter = [], [], []
        for f in sorted(d.glob("seed_*/exam_selector_lib_v1/episodes.csv")):
            with open(f, newline="") as fh:
                rows = [r for r in csv.DictReader(fh) if r["feasible"] == "1"]
            rates.append(np.mean([int(r["success"]) for r in rows]))
            cols.append(np.mean([int(r["collided"]) for r in rows]))
            inter.append(np.mean([int(r.get("trigger") or 0) for r in rows]))
        if rates:
            parts = d.name.split("_")  # risk_<x> (horizon 10) or risk_<x>_h<n>
            x = (float(parts[1]), int(parts[2][1:]) if len(parts) > 2 else 10)
            results[x] = (float(np.mean(rates)), float(np.mean(cols)), float(np.mean(inter)), len(rates))
    for (x, h), (s, c, i, n) in sorted(results.items()):
        print(f"risk {x:<6g} h {h:2d}: success {s:.2%}, collisions {c:.1%}, "
              f"intervened steps per episode {i:.1f} (n={n})")
    best = max(results, key=lambda x: results[x][0])
    (ROOT / "runs/world/threshold.txt").write_text(f"{best[0]} {best[1]}\n")
    print(f"-> chosen: risk {best[0]}, horizon {best[1]}")


if __name__ == "__main__":
    main()
