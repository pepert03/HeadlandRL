"""Robustness to unmodelled dynamics: success per model and perturbation level.

Each feasible exam scenario (regime id by default) is repeated with a
perturbation sampled with a fixed seed (the same for all models).

  uv run python experiments/01_label_free_adaptation/evaluate_unmodelled.py \
      --models E=runs/E/seed_0/best_model.zip F=runs/F/seed_0/student_best.pt --levels 0 0.5 1
  -> experiments/01_label_free_adaptation/results/robustness.{csv,md}
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from common import ROOT, build_env, load_config, load_policy, run, scenarios, wilson  # noqa: E402
from headland_rl.envs.unmodeled import sample_unmodeled  # noqa: E402

# environment configuration of each model type (the observation it expects)
CONFIGS = {"E": "configs/train_E.yaml", "F": "configs/train_F.yaml", "Fj": "configs/train_F_jepa.yaml",
           "D": "configs/train_D.yaml", "Dh": "configs/train_D_hist.yaml", "B": "configs/train_B.yaml",
           "C": "configs/train_C.yaml", "Dpert": "configs/train_D_pert.yaml", "Epert": "configs/train_E_pert.yaml",
           "Elat": "configs/train_E_lat.yaml", "Flat": "configs/train_F_lat.yaml", "Flatj": "configs/train_F_lat_jepa.yaml",
           "Fpert": "configs/train_F_pert.yaml", "Fpertj": "configs/train_F_pert_jepa.yaml",
           "Elats": "configs/train_E_lat_sep.yaml", "Flats": "configs/train_F_lat_sep.yaml",
           "Flatsj": "configs/train_F_lat_sep_jepa.yaml"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path (name in CONFIGS or name:config=path)")
    ap.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--regimes", nargs="+", default=["id"])
    ap.add_argument("--repeats", type=int, default=2, help="different perturbations per scenario")
    ap.add_argument("--limit", type=int, default=None, help="maximum number of scenarios (for tests)")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()

    scenario = scenarios(args.regimes)[: args.limit]
    rows = []
    for spec in args.models:
        name, path = spec.split("=", 1)
        cfg_path = CONFIGS.get(name.split(":")[0], name.split(":")[-1])
        env = build_env(load_config(str(ROOT / cfg_path)))
        policy = load_policy(path)
        for level in args.levels:
            for r in range(args.repeats):
                for s in scenario:
                    rng = np.random.default_rng(1_000_003 * r + s["id"])
                    un = sample_unmodeled(rng, level)
                    outcome = run(env, policy, s, {"unmodeled": un})
                    rows.append({"model": name, "level": level, "repeat": r, **outcome, **un.as_dict()})
            k = sum(x["success"] for x in rows if x["model"] == name and x["level"] == level)
            n = sum(1 for x in rows if x["model"] == name and x["level"] == level)
            lo, hi = wilson(k, n)
            print(f"{name:6s} level {level:.1f}: success {k / n:.2%} [{lo:.0%}-{hi:.0%}] (n={n})", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "robustness.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    names = list(dict.fromkeys(r["model"] for r in rows))
    md = ["| Model | " + " | ".join(f"level {lv:g}" for lv in args.levels) + " |",
          "|---|" + "---|" * len(args.levels)]
    for n_ in names:
        cells = []
        for lv in args.levels:
            subset = [x["success"] for x in rows if x["model"] == n_ and x["level"] == lv]
            cells.append(f"{100 * np.mean(subset):.0f} %")
        md.append(f"| {n_} | " + " | ".join(cells) + " |")
    (out / "robustness.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
