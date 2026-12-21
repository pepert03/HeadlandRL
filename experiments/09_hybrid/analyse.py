"""Analysis of the hand-over (experiment 09): hybrid against its components, per level of unmodelled dynamics.

Success on feasible scenarios. The classical method is deterministic (one value): it is compared with a
one-sample t-test over the 10 seeds of the hybrid; with the learned policy, Welch across seeds.

  uv run python experiments/09_hybrid/analyse.py
"""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
LEVELS = ("0", "0.5", "1")
CONDS = {  # name: (classical, learned)
    "oracle": ("classical_true", "E_pert"),
    "deployable": ("classical_nominal", "F_pert"),
    "desplegable_alarma": ("classical_nominal", "F_pert"),
    "oraculo_selector": ("classical_true", "E_pert"),
    "desplegable_selector": ("classical_nominal", "F_pert"),
}
HANDOVER = {"oraculo_selector": "oracle", "desplegable_selector": "deployable"}  # selector criterion


def rows(p: Path) -> list[dict]:
    with open(p / "exam_eval_set_v1" / "episodes.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["feasible"] == "1"]


def rate(rs: list[dict]) -> float:
    return float(np.mean([int(r["success"]) for r in rs]))


def seeds(fn) -> list:
    out = []
    for s in range(10):
        try:
            out.append(fn(s))
        except FileNotFoundError:
            pass
    return out


def residual(cond: str = "E_res") -> None:
    print(f"\n## {cond} (residual RL) against the real classical method and E_pert")
    for L in LEVELS:
        h = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/{cond}/seed_{s}/levels/level_{L}"))))
        if not len(h):
            continue
        c = rate(rows(ROOT / f"runs/classical_true/level_{L}"))
        a = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/compare_estimators/seed_{s}/E_pert/level_{L}"))))
        print(f"{L:>5} | {h.mean():.1%}±{h.std(ddof=1):.1%} (n={len(h)}) | classical {c:.1%} p={stats.ttest_1samp(h, c).pvalue:.3g}"
              f" | E_pert {a.mean():.1%} p={stats.ttest_ind(h, a, equal_var=False).pvalue:.3g}")


def main() -> None:
    for name, (cl, rl) in CONDS.items():
        print(f"\n## {name}  (classical: {cl}, learned: {rl})")
        print("level | hybrid | classical | learned | p vs classical | p vs learned | triggers (per episode)")
        for L in LEVELS:
            h_rows = seeds(lambda s: rows(ROOT / f"runs/hybrid/{name}/seed_{s}/level_{L}"))
            if not h_rows:
                continue
            h = np.array([rate(r) for r in h_rows])
            c = rate(rows(ROOT / f"runs/{cl}/level_{L}"))
            a = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/compare_estimators/seed_{s}/{rl}/level_{L}"))))
            pc = stats.ttest_1samp(h, c).pvalue
            pa = stats.ttest_ind(h, a, equal_var=False).pvalue
            rel = ""
            if name in HANDOVER:
                r0 = np.array(seeds(lambda s: rate(rows(ROOT / f"runs/hybrid/{HANDOVER[name]}/seed_{s}/level_{L}"))))
                rel = f" | hand-over {r0.mean():.1%} p={stats.ttest_ind(h, r0, equal_var=False).pvalue:.3g}"
            trig = Counter(r.get("trigger") or "none" for rs in h_rows for r in rs)
            n = sum(trig.values())
            tr = ", ".join(f"{k} {v / n:.0%}" for k, v in trig.most_common())
            print(f"{L:>5} | {h.mean():.1%}±{h.std(ddof=1):.1%} | {c:.1%} | {a.mean():.1%}±{a.std(ddof=1):.1%} "
                  f"| {pc:.3g} | {pa:.3g} | {tr}{rel} (n={len(h)})")
        # success per trigger (level 0.5) to see which hand-overs rescue the episode
        L = "0.5"
        h_rows = seeds(lambda s: rows(ROOT / f"runs/hybrid/{name}/seed_{s}/level_{L}"))
        by = {}
        for rs in h_rows:
            for r in rs:
                by.setdefault(r.get("trigger") or "none", []).append(int(r["success"]))
        print(f"  success per trigger (level {L}): "
              + ", ".join(f"{k} {np.mean(v):.0%} (n={len(v)})" for k, v in sorted(by.items())))
    residual()


if __name__ == "__main__":
    main()
