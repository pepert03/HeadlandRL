"""Experiment 36: tables of the final exam (eval_set_v12) and the verdict on each claim fixed in the README.

  python experiments/36_final_exam/analyse.py [--exam eval_set_v12] [--root runs/final36]

Writes `table.csv` (one row per system and condition, with 95 % Wilson intervals) and `result.md` (the tables
and the verdicts) to the experiment folder. The criteria are the usual ones (README).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
V = ("1", "True", "true", "1.0")
SYSTEMS = ["classical", "fpert", "round8", "cp10_v4a", "ss10_r", "nostop_ss10"]
CONDS = ["base", "sensors", "held_out", "both", "mj1", "mj2", "mj1s", "mjr", "mjb", "mjl", "mjlr"]
COND_NAME = {"base": "in-house", "sensors": "in-house + noise", "held_out": "in-house + actuators",
               "both": "in-house + noise + actuators", "mj1": "MuJoCo field", "mj2": "MuJoCo hard field",
               "mj1s": "MuJoCo field + noise", "mjr": "MuJoCo actuators (new)", "mjb": "MuJoCo mud (new)",
               "mjl": "MuJoCo slope (new)", "mjlr": "MuJoCo slope + actuators (new)"}
# blocks of the claims: name -> conditions that are pooled
BLOCKS = {"own no noise": ["base", "held_out"], "own noise": ["sensors", "both"],
           "field no noise": ["mj1", "mj2"], "field noise": ["mj1s"],
           "actuators": ["mjr"], "mud": ["mjb"], "hillside": ["mjl"], "hillside + actuators": ["mjlr"]}
NEW_PHYSICS = ["actuators", "mud", "hillside", "hillside + actuators"]
# claims (README): (key, A, B, [(block, what was predicted)])
CLAIMS = [
    ("A1", "ss10_r", "round8", [("field no noise", "beats"), ("field noise", "replaces")]),
    ("A2", "ss10_r", "round8", [(b, "beats") for b in NEW_PHYSICS]),
    ("A3", "ss10_r", "round8", [("own no noise", "does not replace"), ("own noise", "does not replace")]),
    ("A4", "ss10_r", "cp10_v4a", [("field no noise", "replaces"), ("field noise", "replaces")]),
    ("A5", "round8", "classical", [(b, "beats") for b in BLOCKS]),
    ("A6", "ss10_r", "classical", [(b, "beats") for b in BLOCKS]),
]


def ok(r):
    return r["success"] in V and r["collided"] not in V


def ch(r):
    return r["collided"] in V


def read(root: Path, ex: str, n: str, c: str):
    p = root / n / c / f"exam_{ex}" / "episodes.csv"
    if not p.exists():
        return None
    with open(p, newline="") as f:
        return {(c, int(r["id"])): r for r in csv.DictReader(f)}


def pool_block(root, ex, n, conds):
    out = {}
    for c in conds:
        A = read(root, ex, n, c)
        if A is None:
            return None
        out.update(A)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def figures(A, feasible):
    kp = [k for k in A if k[1] in feasible]
    ki = [k for k in A if k[1] not in feasible]
    return {"n_pos": len(kp), "completes": sum(ok(A[k]) for k in kp), "n": len(A), "collides": sum(ch(A[k]) for k in A),
            "n_imp": len(ki), "crashes_infeas": sum(ch(A[k]) for k in ki)}


def mc(A, B, ks, f):
    a = sum(f(A[k]) and not f(B[k]) for k in ks)
    b = sum(f(B[k]) and not f(A[k]) for k in ks)
    return a, b, (binomtest(a, a + b).pvalue if a + b else 1.0)


def compare(A, B, feasible):
    kp = [k for k in A if k[1] in feasible]
    a, b, p = mc(A, B, kp, ok)
    ca, cb, pc = mc(A, B, list(A), ch)
    fa, fb = figures(A, feasible), figures(B, feasible)
    ea, eb = 100 * fa["completes"] / fa["n_pos"], 100 * fb["completes"] / fb["n_pos"]
    cha, chb = 100 * fa["collides"] / fa["n"], 100 * fb["collides"] / fb["n"]
    diff = ea - eb
    fewer, more_crashes = diff < 0 and p < 0.05, cha > chb and pc < 0.05
    if diff >= 1.5 and p < 0.05 and not more_crashes:
        verdict = "beats"
    elif fewer:
        verdict = "falls short"
    elif not fewer and diff >= -2.0 and not more_crashes:
        verdict = "replaces"
    else:
        verdict = "does not replace"
    return verdict, (f"{ea:.1f} vs {eb:.1f} ({diff:+.1f}; {a}/{b}, p = {p:.2g}); crashes {cha:.1f} vs "
                 f"{chb:.1f} ({ca}/{cb}, p = {pc:.2g})")


def holds(verdict: str, prediction: str) -> bool:
    """'beats' satisfies 'replaces'; 'does not replace' is satisfied by 'does not replace' or 'falls short'."""
    if prediction == "beats":
        return verdict == "beats"
    if prediction == "replaces":
        return verdict in ("beats", "replaces")
    return verdict in ("does not replace", "falls short")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exam", default="eval_set_v12")
    ap.add_argument("--root", default="runs/final36")
    args = ap.parse_args()
    root, ex = ROOT / args.root, args.exam
    scenarios = json.loads((ROOT / f"data/eval/{ex}.json").read_text(encoding="utf-8"))["scenarios"]
    feasible = {int(s["id"]) for s in scenarios if s["feasible"]}
    md = [f"# Final exam: {ex} ({len(scenarios)} scenarios, {len(feasible)} feasible)\n"]

    rows = []
    md.append("## Feasible manoeuvres completed (%; in brackets, % of scenarios with a crash · % of infeasible ones with a crash)\n")
    md.append("| Condition | " + " | ".join(f"`{s}`" for s in SYSTEMS) + " |")
    md.append("|---|" + "---|" * len(SYSTEMS))
    for c in CONDS:
        cells = []
        for s in SYSTEMS:
            A = read(root, ex, s, c)
            if A is None:
                cells.append("—")
                continue
            f = figures(A, feasible)
            lo, hi = wilson(f["completes"], f["n_pos"])
            clo, chi = wilson(f["collides"], f["n"])
            rows.append({"system": s, "condition": c, "n_feasible": f["n_pos"], "completes": f["completes"],
                          "completes_pct": 100 * f["completes"] / f["n_pos"], "completes_ci95": f"{lo:.1f}-{hi:.1f}",
                          "scenarios": f["n"], "collides": f["collides"], "crashes_pct": 100 * f["collides"] / f["n"],
                          "crashes_ci95": f"{clo:.1f}-{chi:.1f}", "infeasible": f["n_imp"], "crashes_infeas": f["crashes_infeas"],
                          "crashes_infeas_pct": 100 * f["crashes_infeas"] / max(f["n_imp"], 1)})
            cells.append(f"{100 * f['completes'] / f['n_pos']:.1f} ({100 * f['collides'] / f['n']:.1f} · "
                          f"{100 * f['crashes_infeas'] / max(f['n_imp'], 1):.1f})")
        md.append(f"| {COND_NAME[c]} (`{c}`) | " + " | ".join(cells) + " |")
    with open(HERE / "table.csv", "w", newline="", encoding="utf-8") as h:
        if rows:
            w = csv.DictWriter(h, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    md.append("\n## Claims fixed before launching\n")
    for key, a, b, preds in CLAIMS:
        results = []
        for bl, prediction in preds:
            A, B = pool_block(root, ex, a, BLOCKS[bl]), pool_block(root, ex, b, BLOCKS[bl])
            if A is None or B is None:
                results.append((bl, prediction, None, "missing"))
                continue
            verdict, t = compare(A, B, feasible)
            results.append((bl, prediction, verdict, t))
        n_ok = sum(v is not None and holds(v, pr) for _, pr, v, _ in results)
        md.append(f"- **{key}: `{a}` vs `{b}` → the prediction holds in {n_ok} of {len(results)} blocks**")
        md += [f"  - {bl} (predicted \"{pr}\"): **{v or 'missing'}**{'' if v is not None and holds(v, pr) else ' (does NOT hold)'} — {t}"
               for bl, pr, v, t in results]

    md.append("\n## The stopping rule: `ss10_r` vs `nostop_ss10` (descriptive)\n")
    for bl, conds in BLOCKS.items():
        A, B = pool_block(root, ex, "ss10_r", conds), pool_block(root, ex, "nostop_ss10", conds)
        if A is None or B is None:
            continue
        ki = [k for k in A if k[1] not in feasible]
        kp = [k for k in A if k[1] in feasible]
        ia, ib, pi = mc(A, B, ki, ch)
        a, b, p = mc(A, B, kp, ok)
        ea = 100 * np.mean([ok(A[k]) for k in kp])
        eb = 100 * np.mean([ok(B[k]) for k in kp])
        md.append(f"- {bl}: completes {ea:.1f} vs {eb:.1f} ({a}/{b}, p = {p:.2g}); crashes in infeasible "
                  f"{100 * np.mean([ch(A[k]) for k in ki]):.1f} vs {100 * np.mean([ch(B[k]) for k in ki]):.1f} "
                  f"({ia}/{ib}, p = {pi:.2g})")
    (HERE / "result.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
