"""Experiment 38: chooses the MPPI variant in development and produces the exam tables.

  python experiments/38_mppi/analyse.py --choose     # rule 1 of the README, on dev_set_v2 (runs/mppi38)
  python experiments/38_mppi/analyse.py              # exam eval_set_v12 (runs/final36): table.csv and result.md
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location("analizar36", ROOT / "experiments/36_final_exam/analyse.py")
a36 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a36)
VARIANTS = ["mppi_a", "mppi_b", "mppi_c", "mppi_d", "mppi_e"]


def choose(root: str = "runs/mppi38", ex: str = "dev_set_v2") -> None:
    scenarios = json.loads((ROOT / f"data/eval/{ex}.json").read_text(encoding="utf-8"))["scenarios"]
    feasible = {int(s["id"]) for s in scenarios if s["feasible"]}
    rows = []
    for v in VARIANTS + ["round8_nocorr"]:
        A = a36.pool_block(ROOT / root, ex, v, ["base", "mj1"])
        if A is None:
            print(f"{v}: missing")
            continue
        f = a36.figures(A, feasible)
        e, c = 100 * f["completes"] / f["n_pos"], 100 * f["collides"] / f["n"]
        print(f"{v}: completes {e:.1f} %, crashes {c:.1f} %")
        if v in VARIANTS:
            rows.append((v, e, c))
    if len(rows) == len(VARIANTS):
        best = max(e for _, e, _ in rows)
        print("CHOSEN:", min((f for f in rows if f[1] > best - 1.0), key=lambda f: f[2])[0])
    else:
        print("Variants missing: nothing chosen")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if "--choose" in sys.argv:
        choose()
    else:
        blocks = list(a36.BLOCKS)
        a36.HERE = HERE  # so as not to overwrite the tables of experiment 36
        a36.SYSTEMS = ["classical", "mppi", "round8", "round8_nocorr", "ss10_r"]
        a36.CLAIMS = [
            ("B1", "ss10_r", "mppi", [(b, "beats") for b in blocks]),
            ("B2", "round8", "mppi", [(b, "beats") for b in blocks[:2]]),
            ("B3", "ss10_r", "round8_nocorr", [("field no noise", "beats")]),
            ("B4", "ss10_r", "round8_nocorr", [(b, "beats") for b in a36.NEW_PHYSICS]),
        ]
        a36.main()
