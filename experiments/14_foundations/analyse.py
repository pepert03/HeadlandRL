"""Table and criterion for part A of experiment 14 (foundations).

  uv run python experiments/14_foundations/analyse.py [--root runs/robustness/oracles] [--exam eval_set_v2]

Reads the exams of `experiments/11_robustness/exam.sh` with `oracle=<condition>` (one folder per repetition) and
compares each variant with the reference (E_pert_val). For each exam condition (base = medium perturbations,
level0, level1): feasible manoeuvres completed (mean, deviation, minimum and maximum across repetitions),
interquartile mean with a bootstrap interval over repetitions, collisions, segments and steering roughness. With the
`base` condition it applies the criterion fixed in the README: "raises the ceiling" (+5 points, Welch p < 0.05) and
"is more reliable" (spread halved and no repetition below 40 %).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF = "E_pert_val"
# from cheapest to most expensive; the `_kl` ones are the amendment of 25 Nov (learning rate adapted to the KL)
VARIANTS = ["E_pert_norm", "E_pert_norm_kl", "E_pert_norm_ln", "E_pert_norm_ln_kl", "E_pert_batch",
             "E_pert_batch_wide", "E_pert_batch_wide_kl", "E_pert_win", "E_pert_win_batch"]
CONDS = {"base": "Medium perturbations", "level0": "No perturbations", "level1": "Maximum perturbations"}
RISE, P_MAX, MIN_REP = 5.0, 0.05, 40.0  # criterion (README)


def replication(path: Path) -> dict | None:
    """Measures of one exam (episodes.csv): success over the feasible ones, collisions over all, segments and steering."""
    f = path / "episodes.csv"
    if not f.exists():
        return None
    with open(f, newline="") as fh:
        rows = list(csv.DictReader(fh))
    feasible = [r for r in rows if int(r["feasible"])]
    ok = [r for r in feasible if int(r["success"])]
    return {"success": 100.0 * len(ok) / max(len(feasible), 1),
            "collisions": 100.0 * sum(int(r["collided"]) for r in rows) / max(len(rows), 1),
            "segments": float(np.mean([float(r["segments"]) for r in ok])) if ok else float("nan"),
            "steering": float(np.mean([float(r["smooth_delta_deg"]) for r in ok])) if ok else float("nan")}


def iqm(x: np.ndarray) -> float:
    """Mean of the central 50 % (interquartile mean)."""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def ci_iqm(x: np.ndarray, n: int = 5000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    b = [iqm(rng.choice(x, size=len(x), replace=True)) for _ in range(n)]
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def curriculum(cond: str, seeds: list[int]) -> str:
    """How many repetitions finished the curriculum (frac = 1 at the last checkpoint)."""
    ended = tot = 0
    for k in seeds:
        f = ROOT / "runs" / cond / f"seed_{k}" / "checkpoints" / "state.json"
        if f.exists():
            tot += 1
            ended += json.loads(f.read_text())["curriculum"]["frac"] >= 1.0 - 1e-9
    return f"{ended} of {tot}" if tot else "–"


def main() -> None:
    from scipy import stats

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/robustness/oracles")
    ap.add_argument("--exam", default="eval_set_v2")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    root = ROOT / args.root
    data: dict = {}
    for cond in [REF] + VARIANTS:
        for c in CONDS:
            reps = {}
            for d in sorted((root / cond).glob("seed_*")) if (root / cond).exists() else []:
                r = replication(d / c / f"exam_{args.exam}")
                if r is not None:
                    reps[int(d.name.split("_")[1])] = r
            if reps:
                data[cond, c] = reps
    if not data:
        print(f"no exams in {root}")
        return
    for c, title in CONDS.items():
        if not any(k[1] == c for k in data):
            continue
        print(f"\n## {title} (`{c}`)\n")
        print("| Condition | Rep. | Completed (mean ± sd) | Min–max | Interquartile mean [95 % CI] | "
              "Against the reference (p) | Collisions | Segments | Steering (°/step) | Curriculum finished |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        ref = np.array([r["success"] for r in data.get((REF, c), {}).values()])
        for cond in [REF] + VARIANTS:
            reps = data.get((cond, c))
            if not reps:
                continue
            x = np.array([r["success"] for r in reps.values()])
            lo, hi = ci_iqm(x) if len(x) > 1 else (float("nan"), float("nan"))
            cmp = "–"
            if cond != REF and len(ref) > 1 and len(x) > 1:
                p = float(stats.ttest_ind(x, ref, equal_var=False).pvalue)
                cmp = f"{x.mean() - ref.mean():+.1f} ({p:.3f})"
            med = {k: float(np.nanmean([r[k] for r in reps.values()])) for k in ("collisions", "segments", "steering")}
            sd = f"{x.std(ddof=1):.1f}" if len(x) > 1 else "–"
            print(f"| {cond} | {len(x)} | {x.mean():.1f} ± {sd} % | {x.min():.0f}–{x.max():.0f} % | "
                  f"{iqm(x):.1f} [{lo:.1f}, {hi:.1f}] % | {cmp} | {med['collisions']:.1f} % | {med['segments']:.2f} | "
                  f"{med['steering']:.2f} | {curriculum(cond, sorted(reps))} |")
    # criterion, with the main condition
    ref = np.array([r["success"] for r in data.get((REF, "base"), {}).values()])
    if len(ref) < 2:
        print("\nThe reference is missing in `base`: the criterion cannot be applied.")
        return
    print("\n## Criterion (medium perturbations)\n")
    adopted = None
    for cond in VARIANTS:
        reps = data.get((cond, "base"))
        if not reps or len(reps) < 2:
            print(f"- {cond}: not examined.")
            continue
        x = np.array([r["success"] for r in reps.values()])
        p = float(stats.ttest_ind(x, ref, equal_var=False).pvalue)
        rises = (x.mean() - ref.mean() >= RISE) and p < P_MAX
        reliable = (x.std(ddof=1) <= 0.5 * ref.std(ddof=1)) and x.min() >= MIN_REP
        print(f"- {cond}: {x.mean() - ref.mean():+.1f} points (p = {p:.3f}); spread {x.std(ddof=1):.1f} against "
              f"{ref.std(ddof=1):.1f}; worst repetition {x.min():.0f} %. Raises the ceiling: **{'yes' if rises else 'no'}**. "
              f"Is more reliable: **{'yes' if reliable else 'no'}**." + ("" if len(x) == len(ref) else
                                                                 f" (Note: {len(x)} repetitions, the reference {len(ref)}.)"))
        if adopted is None and rises:
            adopted = cond
    print(f"\nAdopted recipe (the cheapest that raises the ceiling): **{adopted or 'none'}**.")


if __name__ == "__main__":
    main()
