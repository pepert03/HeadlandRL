"""Experiment 17, second part: keeping the planner with specialists from attempting the impossible.

  uv run python experiments/17_long_manoeuvres/analyse_quorum.py

With the edge-case set (`dev_edge_v1`, half infeasible): collisions in the infeasible scenarios and manoeuvres
completed in the feasible ones, for the eighth round, `lar_lote` and `lar_lote` with each quorum variant.
With the usual development set (`dev_set_v2`): what each variant costs in manoeuvres. Applies the rules fixed in
the README: if the defect is reproduced, which variant removes it without costing manoeuvres.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

VARIANTS = ["lar_q4p", "lar_q5p", "lar_q4", "lar_q5"]  # from least to most restrictive
NAME = {"lar_q4p": "4 of 5, only to start", "lar_q5p": "5 of 5, only to start", "lar_q4": "4 of 5, always",
          "lar_q5": "5 of 5, always"}
EDGE, DEV = "dev_edge_v1", "dev_set_v2"
P_MAX, LOSE, TIE = 0.05, 1.0, 0.5


def binomial_p(x: int, y: int) -> float:
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def read(model: str, cond: str, exam: str) -> dict | None:
    for root in ("runs/reserva17", "runs/reserva15", "runs/modelo16"):
        f = ROOT / root / model / cond / f"exam_{exam}" / "episodes.csv"
        if f.exists():
            return A.read(f)
    return None


def infeasible(a: dict, b: dict) -> tuple[int, int, int, int, int]:
    """In the infeasible scenarios: (collisions of a, collisions of b, only a collides, only b collides, n)."""
    ids = [i for i in a if i in b and not int(a[i]["feasible"])]
    ca, cb = sum(int(a[i]["collided"]) for i in ids), sum(int(b[i]["collided"]) for i in ids)
    x = sum(int(a[i]["collided"]) and not int(b[i]["collided"]) for i in ids)
    y = sum(int(b[i]["collided"]) and not int(a[i]["collided"]) for i in ids)
    return ca, cb, x, y, len(ids)


def success(d: dict) -> float:
    feasible = [r for r in d.values() if int(r["feasible"])]
    return 100 * sum(int(r["success"]) for r in feasible) / max(len(feasible), 1)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    models = ["round8", "lar_lote"] + VARIANTS
    B = {(m, c): read(m, c, EDGE) for m in models for c in ("base", "both")}
    D = {(m, c): read(m, c, DEV) for m in ["lar_lote"] + VARIANTS for c in ("base", "both")}
    print(f"## Edge cases (`{EDGE}`)\n")
    print("| Model | Condition | Infeasible ending in collision | Against `lar_lote` (only this / only `lar_lote`, p) | "
          "Against `round8` (only this / only `round8`, p) | Feasible completed | Out of time (all) |")
    print("|---|---|---|---|---|---|---|")
    for m in models:
        for c in ("both", "base"):
            d = B[m, c]
            if d is None:
                print(f"| {m} | {c} | unfinished | | | | |")
                continue
            vs = []
            for ref in ("lar_lote", "round8"):
                r = B[ref, c]
                if r is None or ref == m:
                    vs.append("–")
                    continue
                ca, cb, x, y, n = infeasible(d, r)
                vs.append(f"{x} / {y} ({binomial_p(x, y):.2g})")
            ca, _, _, _, n = infeasible(d, d)
            print(f"| {m} | {c} | {ca} of {n} ({100 * ca / max(n, 1):.1f} %) | {vs[0]} | {vs[1]} | {success(d):.1f} % | "
                  f"{sum(int(r['timeout']) for r in d.values())} |")
    if B["round8", "both"] is None or B["lar_lote", "both"] is None:
        print("\nThe eighth round or `lar_lote` is missing: no rule is applied yet.")
        return
    ca, cb, x, y, n = infeasible(B["lar_lote", "both"], B["round8", "both"])
    rep = x > y and binomial_p(x, y) < P_MAX
    print(f"\n## Is the defect reproduced?\n\nIn the {n} infeasible scenarios with `both`, `lar_lote` collides in {ca} and the "
          f"eighth round in {cb} (only `lar_lote` {x} / only the eighth {y}, p = {binomial_p(x, y):.2g}). **{'Yes' if rep else 'No'}**.")
    if not rep:
        print("\nNot reproduced: no variant is chosen (README).")
    print(f"\n## What each variant costs (`{DEV}`, mean of `base` and `both`)\n")
    if any(D["lar_lote", c] is None for c in ("base", "both")):
        print("`lar_lote` is missing.")
        return
    ref = sum(success(D["lar_lote", c]) for c in ("base", "both")) / 2
    print(f"- lar_lote: {ref:.1f} %")
    meet = []
    for k, v in enumerate(VARIANTS):
        if any(D[v, c] is None for c in ("base", "both")) or B[v, "both"] is None:
            print(f"- {v} ({NAME[v]}): unfinished.")
            continue
        med = sum(success(D[v, c]) for c in ("base", "both")) / 2
        _, _, x1, y1, _ = infeasible(B[v, "both"], B["lar_lote", "both"])
        _, _, x2, y2, _ = infeasible(B[v, "both"], B["round8", "both"])
        removes = x1 < y1 and binomial_p(x1, y1) < P_MAX and not (x2 > y2 and binomial_p(x2, y2) < P_MAX)
        cheap = med >= ref - LOSE
        print(f"- {v} ({NAME[v]}): {med:.1f} % ({med - ref:+.1f}). Removes the defect: **{'yes' if removes else 'no'}**. "
              f"Does not cost manoeuvres: **{'yes' if cheap else 'no'}**.")
        if removes and cheap:
            meet.append((v, med, k))
    if rep and meet:
        best = max(c[1] for c in meet)
        g = min((c for c in meet if best - c[1] < TIE), key=lambda c: c[2])
        print(f"\nChosen: **{g[0]}** ({NAME[g[0]]}).")
    elif rep:
        print("\nNo variant meets both: negative result.")


if __name__ == "__main__":
    main()
