"""Aggregates experiment 01 over seeds: robustness per model/level/regime and TTA before/after.

  uv run python experiments/01_label_free_adaptation/aggregate.py
  -> experiments/01_label_free_adaptation/results/summary.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
NAMES = {"Fj": "F-JEPA", "Fjpert": "F-JEPA (student with pert.)", "Dpert": "D_pert", "Epert": "E_pert",
         "Elat": "E_lat (oracle)", "Flat": "F_lat", "Flatj": "F_lat-JEPA", "Fpert": "F_pert",
         "Fpertj": "F_pert-JEPA", "Elats": "E_lat_sep (oracle)", "Flats": "F_lat_sep", "Flatsj": "F_lat_sep-JEPA"}


def ms(v):
    v = 100 * np.asarray(v, float)
    return f"{v.mean():.0f} ± {v.std(ddof=1) if len(v) > 1 else 0:.0f}"


def main() -> None:
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    seeds = sorted(p for p in RES.glob("seed_*") if p.is_dir())
    rows = []
    for sd in seeds:
        for f in sorted(sd.glob("**/robustness.csv")):
            for r in csv.DictReader(open(f)):
                r["seed"] = sd.name
                r["model"] = NAMES.get(r["model"].split(":")[0], r["model"])
                rows.append(r)
    models = list(dict.fromkeys(r["model"] for r in rows))
    levels = sorted({float(r["level"]) for r in rows})
    regimes = list(dict.fromkeys(r["regime"] for r in rows))
    out = ["# Experiment 01: unmodelled dynamics", "",
           f"Seeds: {len(seeds)}. Success (%), mean ± standard deviation across seeds.", ""]
    for reg in regimes:
        out += [f"## Robustness · regime {reg}", "",
                "| Model | " + " | ".join(f"level {lv:g}" for lv in levels) + " | drop 0→1 |",
                "|---|" + "---|" * (len(levels) + 1)]
        for m in models:
            cells, per_lv = [], {}
            for lv in levels:
                per_seed = []
                for sd in seeds:
                    subset = [int(r["success"]) for r in rows if r["model"] == m and float(r["level"]) == lv
                           and r["regime"] == reg and r["seed"] == sd.name]
                    if subset:
                        per_seed.append(np.mean(subset))
                per_lv[lv] = per_seed
                cells.append(ms(per_seed) if per_seed else "-")
            drop = [a - b for a, b in zip(per_lv[levels[0]], per_lv[levels[-1]])]
            out.append(f"| {m} | " + " | ".join(cells) + f" | {ms(drop) if drop else '-'} |")
        out.append("")
    tags = sorted({str(p.relative_to(sd)) for sd in seeds for p in sd.glob("**/tta_*.json")})
    out += ["## Label-free re-fitting (regimes id + OOD dynamics)", "",
            "| Student | Perturbation | before | round 1 | round 2 | round 3 | gain | seeds that improve |",
            "|---|---|---|---|---|---|---|---|"]
    for t in tags:
        ds = [json.loads((sd / t).read_text()) for sd in seeds if (sd / t).exists()]
        subdir = Path(t).parent.name
        who = {"": "F-JEPA", "lat": "F_lat-JEPA", "fpert": "F_pert-JEPA", "latsep": "F_lat_sep-JEPA"}.get(subdir, subdir)
        before = [d["before"] for d in ds]
        rnds = [[d["rounds"][i]["exam_success"] for d in ds] for i in range(len(ds[0]["rounds"]))]
        gain = [r - b for r, b in zip(rnds[-1], before)]
        name = ", ".join(f"{k}={v:g}" for k, v in ds[0]["perturbation"].items() if v)
        out.append(f"| {who} | {name} | {ms(before)} | " + " | ".join(ms(r) for r in rnds)
                   + f" | {ms(gain)} | {sum(g > 0 for g in gain)}/{len(gain)} |")
    md = "\n".join(out) + "\n"
    (RES / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
