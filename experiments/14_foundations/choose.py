"""Picks the winning configuration of the hyperparameter search (experiment 14, part A) using VALIDATION.

  uv run python experiments/14_foundations/choose.py

Reads runs/E_busq_<k>/seed_<s>/evaluations.npz (what scripts/train.py saves at each validation: success on the
200 library scenarios held out from training, always the same ones). Per configuration: the best validation
success of each repetition (what best_model is chosen with), its mean, at which step 50 % is exceeded and
whether the curriculum was finished. Rule (README, fixed before launching): the highest mean best success wins;
if two are within 1 point, the one that exceeds 50 % first. It only proceeds to confirmation (10 repetitions and
exam) if it is at most 2 points below the reference on those same seeds. The exam is not touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
REF, SEEDS = "E_pert_val", (0, 1, 2)
DESCRIPTIONS = {1: "scaled, KL 0.03", 2: "scaled, floor 0.2", 3: "scaled, floor 0.2 and KL 0.03",
        4: "unscaled, KL 0.03", 5: "unscaled, floor 0.2", 6: "unscaled, floor 0.2 and KL 0.03",
        7: "unscaled, only reward normalised"}
REF_MARGIN, TIE = 2.0, 1.0


def replication(cond: str, seed: int) -> dict | None:
    d = ROOT / "runs" / cond / f"seed_{seed}"
    f = d / "evaluations.npz"
    if not f.exists():
        return None
    e = np.load(f)
    t, s = np.asarray(e["timesteps"], float), 100.0 * np.asarray(e["successes"]).mean(axis=1)
    step50 = float(t[np.argmax(s >= 50.0)]) / 1e6 if (s >= 50.0).any() else float("inf")
    st = d / "checkpoints" / "state.json"
    frac = json.loads(st.read_text())["curriculum"]["frac"] if st.exists() else float("nan")
    return {"best": float(s.max()), "final": float(s[-1]), "step50": step50, "steps": float(t[-1]) / 1e6, "frac": frac}


def row(name: str, reps: list[dict]) -> tuple[str, float, float]:
    mej = np.array([r["best"] for r in reps])
    p50 = np.array([r["step50"] for r in reps])
    ended = sum(r["frac"] >= 1.0 - 1e-9 for r in reps if not np.isnan(r["frac"]))
    known = sum(not np.isnan(r["frac"]) for r in reps)
    p50s = " / ".join("–" if np.isinf(p) else f"{p:.1f}" for p in p50)
    med50 = float(np.mean(p50)) if np.isfinite(p50).all() else float("inf")
    per_rep = " / ".join(f"{m:.1f}" for m in mej)
    curr = f"{ended} of {known}" if known else "–"
    steps = " / ".join(f"{r['steps']:.0f}" for r in reps)
    txt = f"| {name} | {len(reps)} | {mej.mean():.1f} % | {per_rep} | {p50s} | {curr} | {steps} |"
    return txt, float(mej.mean()), med50


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    print("| Configuration | Rep. | Best validation (mean) | Per repetition | Exceeds 50 % at (M steps) | "
          "Curriculum finished | Steps trained (M) |")
    print("|---|---|---|---|---|---|---|")
    ref = [r for r in (replication(REF, s) for s in SEEDS) if r]
    ref_mean = float("nan")
    if ref:
        txt, ref_mean, _ = row(f"Reference ({REF}, unnormalised)", ref)
        print(txt)
    results = {}
    for k, d in DESCRIPTIONS.items():
        reps = [r for r in (replication(f"E_busq_{k}", s) for s in SEEDS) if r]
        if not reps:
            print(f"| {k}: {d} | 0 | no data | | | | |")
            continue
        txt, mean, p50 = row(f"{k}: {d}", reps)
        print(txt)
        if len(reps) == len(SEEDS):
            results[k] = (mean, p50)
    if len(results) < len(DESCRIPTIONS):
        print(f"\nRepetitions missing ({len(results)} of {len(DESCRIPTIONS)} configurations complete): no choice yet.")
        return
    best = max(m for m, _ in results.values())
    cand = sorted((k for k, (m, _) in results.items() if m >= best - TIE), key=lambda k: (results[k][1], -results[k][0]))
    g = cand[0]
    print(f"\nWinner by the fixed rule: **configuration {g}** ({DESCRIPTIONS[g]}), {results[g][0]:.1f} % validation"
          + (f" (tie within {TIE:g} point with {', '.join(str(c) for c in cand[1:])}; it is the one that first exceeds "
             f"50 %)." if len(cand) > 1 else "."))
    if not np.isnan(ref_mean):
        passes = results[g][0] >= ref_mean - REF_MARGIN
        print(f"Reference on the same seeds: {ref_mean:.1f} %. Proceeds to confirmation (10 repetitions and exam): "
              f"**{'yes' if passes else 'no'}** (at least {ref_mean - REF_MARGIN:.1f} % is required).")


if __name__ == "__main__":
    main()
