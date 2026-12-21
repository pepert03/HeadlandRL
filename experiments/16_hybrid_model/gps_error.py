"""What localisation error there was in each episode and whether it explains the collisions (experiment 16, part D).

  uv run python experiments/16_hybrid_model/gps_error.py [--model round8] [--exam dev_set_v2]

Runs no episode. The GPS error of each scenario comes from its seed (HeadlandTurnEnv:
default_rng([id, 303]), one draw of the bias at the start and then, at each step, the bias and the jumps), so it
can be reconstructed step by step knowing how long the episode lasted. Compares the episodes that ended in a
collision with the rest: whether a jump was active at the end and how large the position error was. Descriptive.
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from headland_rl.envs.held_out import NOMINAL_GPS  # noqa: E402

_spec = importlib.util.spec_from_file_location("analizar15", ROOT / "experiments/15_pool/analyse.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

LEVEL = {"gps": 1.0, "gps_both": 1.0, "gps2": 2.0}
DT = 0.1


def errors(seed: int, steps: int, level: float) -> tuple[np.ndarray, np.ndarray]:
    """Position bias and jump (steps + 1, 2) of an episode, with the same randomness as the environment."""
    g = NOMINAL_GPS.scaled(level)
    rng = np.random.default_rng([int(seed), 303])
    bias = g.bias_std * rng.normal(size=2)
    jump, left = np.zeros(2), 0
    a = math.exp(-DT / g.bias_tau)
    B, J = [], []
    for _ in range(steps + 1):  # one measurement at the start and one after each step
        bias = a * bias + g.bias_std * math.sqrt(1.0 - a * a) * rng.normal(size=2)
        if left > 0:
            left -= 1
            if left == 0:
                jump = np.zeros(2)
        elif rng.random() < g.jump_rate * DT:
            jump = g.jump_std * rng.normal(size=2)
            left = max(int(round(g.jump_dur / DT)), 1)
        B.append(bias.copy())
        J.append(jump.copy())
    return np.array(B), np.array(J)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/modelo16")
    ap.add_argument("--exam", default="dev_set_v2")
    ap.add_argument("--model", default="round8")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    print(f"`{args.model}` on `{args.exam}`. Last 3 s of each episode.\n")
    print("| Condition | Episodes | End in collision | With a jump in the last 3 s | Collisions among those with "
          "a jump | Collisions among those without | Final position error, collisions (median) | The rest (median) | "
          "Final bias, collisions | The rest |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for c, level in LEVEL.items():
        f = ROOT / args.root / args.model / c / f"exam_{args.exam}" / "episodes.csv"
        if not f.exists():
            continue
        eps = A.read(f)
        rows = []
        for i, r in eps.items():
            steps = max(int(round(float(r["time_s"]) / DT)), 1)
            B, J = errors(i, steps, level)
            ended = slice(max(steps - 30, 0), steps + 1)
            jump_m = bool(np.abs(J[ended]).sum() > 0)
            err = float(np.hypot(*(B[ended] + J[ended]).T).max())
            rows.append((int(r["collided"]), jump_m, err, float(np.hypot(*B[-1]))))
        F = np.array(rows, float)
        ch, out = F[:, 0] == 1, F[:, 1] == 1
        med = lambda m, k: float(np.median(F[m, k])) if m.any() else float("nan")  # noqa: E731
        print(f"| {c} | {len(F)} | {int(ch.sum())} | {int(out.sum())} ({100 * out.mean():.0f} %) | "
              f"{int((ch & out).sum())} of {int(out.sum())} ({100 * (ch & out).sum() / max(out.sum(), 1):.1f} %) | "
              f"{int((ch & ~out).sum())} of {int((~out).sum())} ({100 * (ch & ~out).sum() / max((~out).sum(), 1):.1f} %) | "
              f"{100 * med(ch, 2):.1f} cm | {100 * med(~ch, 2):.1f} cm | {100 * med(ch, 3):.1f} cm | {100 * med(~ch, 3):.1f} cm |")


if __name__ == "__main__":
    main()
