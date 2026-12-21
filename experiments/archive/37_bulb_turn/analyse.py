"""Experiment 37: figures and verdicts for the rules fixed in the README.

  python experiments/archive/37_bulb_turn/analyse.py              -> experiments/archive/37_bulb_turn/result.md   (bb10_r)
  python experiments/archive/37_bulb_turn/analyse.py --version c  -> experiments/archive/37_bulb_turn/result_c.md (bc10_r)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/bulb37"
EXAMS = {"walls6": "data/eval/dev_set_v2_walls6.json", "walls2": "data/eval/dev_set_v2.json"}
SYSTEMS = ("ss10_r", "bb10_r")
CONDS = ("mj1", "base")


def read(system: str, cond: str, ex: str) -> dict[int, dict]:
    f = OUT / system / cond / f"exam_{Path(EXAMS[ex]).stem}" / "episodes.csv"
    return {int(r["id"]): r for r in csv.DictReader(f.open(encoding="utf-8"))}


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Scenarios where only A satisfies it, where only B does, and two-sided p."""
    sa = sum(x and not y for x, y in zip(a, b))
    sb = sum(y and not x for x, y in zip(a, b))
    return sa, sb, (binomtest(sa, sa + sb).pvalue if sa + sb else 1.0)


def main() -> None:
    global SYSTEMS
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", choices=["b", "c"], default="b")
    version = ap.parse_args().version
    if version == "c":
        SYSTEMS = ("ss10_r", "bc10_r")
    lines = ["# Experiment 37 · Result", ""]
    bulb = {s["id"]: bool(s.get("bulb")) for s in
                json.loads((ROOT / EXAMS["walls6"]).read_text(encoding="utf-8"))["scenarios"]}
    verdict = {}
    for ex in EXAMS:
        lines += [f"## {ex} ({EXAMS[ex]})", "",
                   "| System | Condition | Completes | Crashes | Crashes in infeasible | Bulb turns made | Time where it fits |",
                   "|---|---|---|---|---|---|---|"]
        for cond in CONDS:
            E = {s: read(s, cond, ex) for s in SYSTEMS}
            ids = sorted(set(E[SYSTEMS[0]]) & set(E[SYSTEMS[1]]))
            feasible = [i for i in ids if E["ss10_r"][i]["feasible"] == "1"]
            imp = [i for i in ids if E["ss10_r"][i]["feasible"] != "1"]
            bb = [i for i in feasible if bulb.get(i)] if ex == "walls6" else []
            for s in SYSTEMS:
                r = E[s]
                ok = [i for i in feasible if r[i]["success"] == "1"]
                okb = [i for i in bb if r[i]["success"] == "1"]
                bulb_done = [i for i in okb if r[i]["segments"] == "1"]
                tb = np.mean([float(r[i]["time_s"]) for i in okb]) if okb else float("nan")
                lines.append(
                    f"| `{s}` | {cond} | {100 * len(ok) / len(feasible):.1f} % | "
                    f"{100 * np.mean([r[i]['collided'] == '1' for i in ids]):.1f} % | "
                    f"{100 * np.mean([r[i]['collided'] == '1' for i in imp]):.1f} % | "
                    + (f"{len(bulb_done)} of {len(okb)} completed ({len(bb)} where it fits) | {tb:.1f} s |"
                       if bb else "– | – |"))
            A, B = E[SYSTEMS[0]], E[SYSTEMS[1]]
            c = mcnemar([A[i]["success"] == "1" for i in feasible], [B[i]["success"] == "1" for i in feasible])
            k = mcnemar([A[i]["collided"] == "1" for i in ids], [B[i]["collided"] == "1" for i in ids])
            diff = 100 * (sum(B[i]["success"] == "1" for i in feasible) - sum(A[i]["success"] == "1" for i in feasible)) / len(feasible)
            verdict[(ex, cond)] = {"diff": diff, "succ_test": c, "crash_test": k}
            if bb:
                okB = [i for i in bb if B[i]["success"] == "1"]
                frac = sum(B[i]["segments"] == "1" for i in okB) / max(1, len(okB))
                both_ = [i for i in bb if A[i]["success"] == "1" and B[i]["success"] == "1"]
                ta = np.array([float(A[i]["time_s"]) for i in both_])
                tb_ = np.array([float(B[i]["time_s"]) for i in both_])
                pt = wilcoxon(tb_ - ta - 5.0, alternative="less").pvalue if len(both_) > 5 else 1.0
                verdict[(ex, cond)].update(frac=frac, n_both=len(both_), ta=ta.mean() if len(ta) else 0,
                                             tb=tb_.mean() if len(tb_) else 0, pt=pt)
        lines.append("")
    # rules (README): on walls6
    lines += ["## Rules", ""]
    m, b = verdict[("walls6", "mj1")], verdict[("walls6", "base")]
    p1 = m["frac"] >= 0.5
    p2 = m["tb"] <= m["ta"] + 5.0
    p3 = all(v["diff"] >= -2 and not (v["crash_test"][1] > v["crash_test"][0] and v["crash_test"][2] < 0.05) for v in (m, b))
    lines += [
        f"- **P1, learns the bulb turn** (MuJoCo field): {100 * m['frac']:.0f} % of the bulb-turn manoeuvres completed "
        f"forwards only, where it fits (half is needed) → {'holds' if p1 else 'does not hold'}.",
        f"- **P2, not much slower** (those completed by both, {m['n_both']}): {m['tb']:.1f} s vs "
        f"{m['ta']:.1f} s, {m['tb'] - m['ta']:+.1f} s (at most +5 s; p of being below +5 s = {m['pt']:.3g}) "
        f"→ {'holds' if p2 else 'does not hold'}.",
        "- **P3, does not lose** (MuJoCo field and our own simulator): "
        + "; ".join(f"{c}: completes {v['diff']:+.1f} points (p = {v['succ_test'][2]:.3g}), scenarios with a crash "
                    f"{v['crash_test'][1]} more and {v['crash_test'][0]} fewer (p = {v['crash_test'][2]:.3g})"
                    for c, v in (("field", m), ("in-house", b)))
        + f" → {'holds' if p3 else 'does not hold'}.",
        "", f"**Candidate: {'yes' if p1 and p2 and p3 else 'no'}.** With the walls at 2 m (for information only): "
        + "; ".join(f"{c}: completes {verdict[('walls2', c)]['diff']:+.1f} points, scenarios with a crash "
                    f"{verdict[('walls2', c)]['crash_test'][1]} more and {verdict[('walls2', c)]['crash_test'][0]} fewer"
                    for c in CONDS) + "."]
    (Path(__file__).parent / ("result.md" if version == "b" else "result_c.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
