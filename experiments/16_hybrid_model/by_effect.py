"""Which effects of the reserved dynamics explain the ceiling's room (experiment 16, part A).

  uv run python experiments/16_hybrid_model/by_effect.py [--cond held_out2] [--level 2.0]

Runs no episode. The reserved dynamics of each scenario are drawn with the scenario's seed
(HeadlandTurnEnv.reset: default_rng([id, 101]) and sample_reserved), so which effects each one had active can be
reconstructed. For each effect: in the scenarios where it is active and where it is not, how much the eighth round
completes and collides, how much the ceiling does, and how many scenarios the ceiling gains. Descriptive: not part
of any criterion.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from headland_rl.envs.held_out import RESERVED_NAMES, sample_reserved  # noqa: E402

_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

NAME = {"steer_offset_deg": "Misaligned wheels", "steer_rate_deg_s": "Rate-limited steering",
          "steer_asym": "Shorter steering stop on one side", "speed_gain": "Moves further than the wheels indicate",
          "drift_mps": "Lateral drift", "yaw_noise_dps": "Heading jolts"}
CORRECTED_TODAY = {"steer_offset_deg": "yes", "steer_rate_deg_s": "no", "steer_asym": "no", "speed_gain": "yes",
               "drift_mps": "yes", "yaw_noise_dps": "no (random)"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/modelo16")
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--cond", default="held_out2")
    ap.add_argument("--level", type=float, default=2.0)
    ap.add_argument("--ref", default="round8")
    ap.add_argument("--model", default="ceiling")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    a = A.read(ROOT / args.root / args.model / args.cond / f"exam_{args.exam}" / "episodes.csv")
    b = A.read(ROOT / args.root / args.ref / args.cond / f"exam_{args.exam}" / "episodes.csv")
    active = {}
    for i in b:
        rs = sample_reserved(np.random.default_rng([int(i), 101]), args.level)
        active[i] = {n: getattr(rs, n) != 0 for n in RESERVED_NAMES}
    feasible = [i for i in b if A.is_feasible(b[i])]
    print(f"`{args.cond}` on `{args.exam}` ({len(feasible)} feasible out of {len(b)}); `{args.model}` against `{args.ref}`\n")
    print(f"| Effect | Today's correction covers it | Active | Feasible scenarios | `{args.ref}` completes | "
          f"`{args.model}` completes | Difference | `{args.ref}` collides | `{args.model}` collides |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in RESERVED_NAMES:
        for on in (True, False):
            ids = [i for i in feasible if active[i][n] == on]
            tod = [i for i in b if active[i][n] == on]
            f = lambda d, col, s: 100 * sum(int(d[i][col]) for i in s) / max(len(s), 1)  # noqa: E731
            print(f"| {NAME[n]} | {CORRECTED_TODAY[n]} | {'yes' if on else 'no'} | {len(ids)} | {f(b, 'success', ids):.1f} % | "
                  f"{f(a, 'success', ids):.1f} % | {f(a, 'success', ids) - f(b, 'success', ids):+.1f} | "
                  f"{f(b, 'collided', tod):.1f} % | {f(a, 'collided', tod):.1f} % |")
    # linear regression of the reference outcome on the 6 effects (linear probability model, descriptive only)
    X = np.array([[1.0] + [float(active[i][n]) for n in RESERVED_NAMES] for i in feasible])
    for name, d, col, s in ((f"completing ({args.ref})", b, "success", feasible), (f"completing ({args.model})", a, "success", feasible)):
        y = np.array([float(d[i][col]) for i in s])
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        print(f"\nEffect of each one on {name}, in points, with the others fixed: "
              + "; ".join(f"{NAME[n]}: {100 * w[k + 1]:+.1f}" for k, n in enumerate(RESERVED_NAMES)))
    Xt = np.array([[1.0] + [float(active[i][n]) for n in RESERVED_NAMES] for i in b])
    y = np.array([float(b[i]["collided"]) for i in b])
    w = np.linalg.lstsq(Xt, y, rcond=None)[0]
    print(f"\nEffect of each one on colliding ({args.ref}), in points: "
          + "; ".join(f"{NAME[n]}: {100 * w[k + 1]:+.1f}" for k, n in enumerate(RESERVED_NAMES)))


if __name__ == "__main__":
    main()
