"""Exam of the stop alarm (or of the shield): F_pert with it against F_pert alone, per level of unmodelled
dynamics.

Pairs scenario by scenario (F_pert is deterministic: until the alarm fires or the shield intervenes,
both episodes are identical) runs/world/<cond>/seed_<s>/level_<L>/ with
runs/compare_estimators/seed_<s>/F_pert/level_<L>/.

Alarm criterion (fixed before the exam): it is useful if it reduces F_pert's collisions (all exam
scenarios; Welch, p < 0.05) at all three levels, interrupting on average at most 5 % of the
manoeuvres that F_pert completes. Shield criterion: it improves success on feasible scenarios
(Welch, p < 0.05) at some level without getting worse at any.

  uv run python experiments/04_latent_world_model/analyse_stop.py [--cond shield]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]


def load(p: Path) -> dict[int, dict]:
    with open(p / "exam_eval_set_v1/episodes.csv", newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="stop_alarm", choices=["stop_alarm", "shield"])
    cond = ap.parse_args().cond
    for L in ("0", "0.5", "1"):
        rows = []
        mism = 0
        for s in range(10):
            pa, pb = ROOT / f"runs/world/{cond}/seed_{s}/level_{L}", ROOT / f"runs/compare_estimators/seed_{s}/F_pert/level_{L}"
            if not ((pa / "exam_eval_set_v1/episodes.csv").exists() and (pb / "exam_eval_set_v1/episodes.csv").exists()):
                continue
            a, b = load(pa), load(pb)
            ids = sorted(set(a) & set(b))
            feas = [i for i in ids if b[i]["feasible"] == "1"]
            ok = [i for i in feas if b[i]["success"] == "1"]
            col = [i for i in ids if b[i]["collided"] == "1"]
            inf = [i for i in ids if b[i]["feasible"] == "0"]
            # without an alarm, the episode must be identical to that of F_pert alone
            mism += sum(a[i]["success"] != b[i]["success"] or a[i]["collided"] != b[i]["collided"]
                        for i in ids if a[i]["trigger"] == "")
            fired = [i for i in ids if a[i]["trigger"] != ""]
            rows.append({
                "stops": len(fired) / len(ids),
                # of the episodes with an alarm, what F_pert alone would have done
                "would_collide": np.mean([b[i]["collided"] == "1" for i in fired]) if fired else np.nan,
                "iba_a_completar": np.mean([b[i]["success"] == "1" for i in fired]) if fired else np.nan,
                "exito_b": np.mean([int(b[i]["success"]) for i in feas]),
                "exito_a": np.mean([int(a[i]["success"]) for i in feas]),
                "choque_b": np.mean([int(b[i]["collided"]) for i in ids]),
                "choque_a": np.mean([int(a[i]["collided"]) for i in ids]),
                "unnecessary": np.mean([a[i]["trigger"] != "" and a[i]["success"] == "0" for i in ok]),
                "avoided": np.mean([a[i]["collided"] == "0" for i in col]) if col else np.nan,
                "imposibles_b": np.mean([b[i]["collided"] == "0" for i in inf]) if inf else np.nan,
                "imposibles_a": np.mean([a[i]["collided"] == "0" for i in inf]) if inf else np.nan,
            })
        if not rows:
            continue
        m = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        p_col = stats.ttest_ind(m["choque_a"], m["choque_b"], equal_var=False).pvalue
        p_ok = stats.ttest_ind(m["exito_a"], m["exito_b"], equal_var=False).pvalue
        print(f"level {L} (n={len(rows)}): collisions {m['choque_b'].mean():.1%} -> {m['choque_a'].mean():.1%} "
              f"(p={p_col:.3g}), avoided {np.nanmean(m['avoided']):.1%}; success {m['exito_b'].mean():.1%} -> "
              f"{m['exito_a'].mean():.1%} (p={p_ok:.3g}); unnecessary stops {m['unnecessary'].mean():.1%}; "
              f"recognises infeasible {np.nanmean(m['imposibles_b']):.1%} -> {np.nanmean(m['imposibles_a']):.1%}; "
              f"episodes without alarm that differ from F_pert: {mism}")
        print(f"   alarm in {m['stops'].mean():.1%} of the episodes; in them F_pert alone would have collided in "
              f"{np.nanmean(m['would_collide']):.1%} and completed in {np.nanmean(m['iba_a_completar']):.1%}")


if __name__ == "__main__":
    main()
