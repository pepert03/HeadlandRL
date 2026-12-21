"""Chooses the stop alarm (risk, h, patience) with the TRAINING library, never with the exam.

Compares, scenario by scenario, F_pert with the alarm (runs/world/stop_calib/r<x>_h<h>_p<k>/seed_<s>/)
with F_pert alone (runs/world/calibration/riesgo_1.0/seed_<s>/, the shield without intervening), 400
scenarios at level 0.5. Rule fixed before the exam: among the alarms that interrupt at most 5 % of the
manoeuvres F_pert completes, the one that avoids the most collisions. Writes runs/world/stop.txt
("risk h patience", or "none" = none).

  uv run python experiments/04_latent_world_model/choose_stop.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CAL = ROOT / "runs/world/stop_calib"
BASE_SPEC = ROOT / "runs/world/calibration/riesgo_1.0"
MAX_UNNECESSARY = 0.05


def load(p: Path) -> dict[int, dict]:
    with open(p / "exam_selector_lib_v1/episodes.csv", newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def compare(base: dict, alarm: dict) -> dict:
    ok = [i for i, r in base.items() if r["success"] == "1"]
    col = [i for i, r in base.items() if r["collided"] == "1"]
    # unnecessary: F_pert alone completed the manoeuvre and with the alarm it did not (stopping already at the goal does not count)
    cut = [alarm[i]["trigger"] != "" and alarm[i]["success"] == "0" for i in ok]
    return {"unnecessary": np.mean(cut) if ok else 0.0,
            "avoided": np.mean([alarm[i]["collided"] == "0" for i in col]) if col else 0.0,
            "success": np.mean([int(r["success"]) for r in alarm.values()]),
            "collisions": np.mean([int(r["collided"]) for r in alarm.values()]),
            "stops": np.mean([r["trigger"] != "" for r in alarm.values()])}


def main() -> None:
    results = {}
    for d in sorted(CAL.glob("r*_h*_p*")):
        r, h, k = d.name.split("_")
        stats = [compare(load(BASE_SPEC / s.name), load(s)) for s in sorted(d.glob("seed_*"))
                 if (s / "exam_selector_lib_v1/episodes.csv").exists() and (BASE_SPEC / s.name).exists()]
        if stats:
            results[(float(r[1:]), int(h[1:]), int(k[1:]))] = {key: float(np.mean([x[key] for x in stats]))
                                                            for key in stats[0]} | {"n": len(stats)}
    base = [load(BASE_SPEC / f"seed_{s}") for s in range(3) if (BASE_SPEC / f"seed_{s}").exists()]
    print(f"F_pert alone: success {np.mean([np.mean([int(r['success']) for r in b.values()]) for b in base]):.1%}, "
          f"collisions {np.mean([np.mean([int(r['collided']) for r in b.values()]) for b in base]):.1%}")
    for (r, h, k), v in sorted(results.items()):
        print(f"risk {r:<7g} h {h:2d} patience {k}: unnecessary stops {v['unnecessary']:.1%}, "
              f"collisions avoided {v['avoided']:.1%} | success {v['success']:.1%}, collisions {v['collisions']:.1%}, "
              f"stops {v['stops']:.1%} (n={v['n']})")
    ok = {c: v for c, v in results.items() if v["unnecessary"] <= MAX_UNNECESSARY}
    out = ROOT / "runs/world/stop.txt"
    if not ok:
        out.write_text("none\n")
        print(f"-> no alarm interrupts <= {MAX_UNNECESSARY:.0%} of the good manoeuvres")
        return
    best = max(ok, key=lambda c: (ok[c]["avoided"], -ok[c]["unnecessary"]))
    out.write_text(f"{best[0]:g} {best[1]} {best[2]}\n")
    print(f"-> chosen: risk {best[0]:g}, h {best[1]}, patience {best[2]}")


if __name__ == "__main__":
    main()
