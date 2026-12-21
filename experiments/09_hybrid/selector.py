"""Selector at the start (experiment 09): decides whether the learned policy drives from the beginning.

Trained on 400 scenarios of the training LIBRARY (data/eval/selector_lib_v1.json), never on
the exam. For each scenario the success of the hand-over (classical + hand-over when stuck, which is what
drives if the selector does not choose the learned policy) and that of the learned policy from the start are
known, both as the mean of 10 seeds. Two logistic regressions predict each success from:
  - the vineyard: headland width, row spacing, alleys to skip;
  - the vehicle (only the oracle, which knows it): wheelbase, maximum angle, delays;
  - the classical method's INITIAL plan: margin used, segments, length.
It chooses the learned policy if p_learned - p_handover > threshold; the threshold is chosen by cross-validation.

  uv run python experiments/09_hybrid/selector.py           # cross-validation and final fit
  -> experiments/09_hybrid/selector_{oracle,deployable}.json
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOM = ("headland_width", "row_spacing", "n_lanes")
VEH = ("L", "delta_max_deg", "tau_v", "tau_delta")
CONDS = {  # name: (hand-over on the library, learned, uses vehicle)
    "oracle": ("oracle", "E_pert", True),
    "deployable": ("deployable", "F_pert", False),
}


def feature_names(veh: bool) -> list[str]:
    return list(GEOM) + (list(VEH) if veh else []) + [
        "m020", "m010", "m000", "no_plan", "seg1", "seg2", "seg3", "seg4", "seg5", "plan_length"]


def features(geom: dict, veh: dict | None, margin, segments: int, length: float) -> np.ndarray:
    """Input vector (not normalised). margin None/-1 = no plan."""
    m = -1.0 if margin in (None, "") else float(margin)
    x = [float(geom[k]) for k in GEOM] + ([float(veh[k]) for k in VEH] if veh is not None else [])
    x += [m == 0.2, m == 0.1, m == 0.0, m < 0] + [segments == k for k in range(1, 5)] + [segments >= 5]
    x += [float(length)]
    return np.asarray(x, np.float64)


def _load(p: Path) -> dict[int, dict]:
    with open(p, newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def dataset(handover: str, rl: str, veh: bool):
    """Labels: success of the HAND-OVER (what drives if the selector does not choose the learned policy) and of
    the learned policy from the start, both as the mean of 10 seeds. Inputs: the tracker's INITIAL plan."""
    R = ROOT / "runs/selector"
    hyb = [_load(R / "handover" / handover / f"seed_{s}/exam_selector_lib_v1/episodes.csv") for s in range(10)]
    seeds = [_load(R / rl / f"seed_{s}/exam_selector_lib_v1/episodes.csv") for s in range(10)]
    c = hyb[0]
    ids = sorted(c)
    X = np.stack([features(c[i], c[i] if veh else None, c[i]["plan0_margin"], int(c[i]["plan0_segments"]),
                           float(c[i]["plan0_length"])) for i in ids])
    yc = np.array([np.mean([int(h[i]["success"]) for h in hyb]) for i in ids])
    yr = np.array([np.mean([int(s[i]["success"]) for s in seeds]) for i in ids])
    return X, yc, yr


def fit_logistic(X, y, l2=1.0, iters=500):
    """Logistic regression with a fractional target (cross-entropy), Newton with L2."""
    Xb = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(Xb.shape[1])
    reg = l2 * np.eye(len(w))
    reg[-1, -1] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Xb @ w))
        g = Xb.T @ (p - y) + reg @ w
        H = Xb.T @ (Xb * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(len(w))
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


class Selector:
    def __init__(self, mu, sd, wc, wr, thr: float, veh: bool):
        self.mu, self.sd, self.wc, self.wr = (np.asarray(a, np.float64) for a in (mu, sd, wc, wr))
        self.thr, self.veh = float(thr), bool(veh)

    def scores(self, X: np.ndarray):
        Z = np.hstack([(X - self.mu) / self.sd, np.ones((len(X), 1))])
        return 1 / (1 + np.exp(-Z @ self.wc)), 1 / (1 + np.exp(-Z @ self.wr))

    def choose_rl(self, X: np.ndarray) -> np.ndarray:
        pc, pr = self.scores(np.atleast_2d(X))
        return pr - pc > self.thr

    @staticmethod
    def train(X, yc, yr, thr: float, veh: bool, l2=1.0) -> "Selector":
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        return Selector(mu, sd, fit_logistic(Z, yc, l2), fit_logistic(Z, yr, l2), thr, veh)

    def save(self, p: Path) -> None:
        p.write_text(json.dumps({k: (v.tolist() if isinstance(v, np.ndarray) else v)
                                 for k, v in vars(self).items()}, indent=1))

    @staticmethod
    def load(p) -> "Selector":
        d = json.loads(Path(p).read_text())
        return Selector(d["mu"], d["sd"], d["wc"], d["wr"], d["thr"], d["veh"])

    def __call__(self, env, tracker) -> str:
        """HybridPolicy interface: 'rl' or 'classical' after the tracker's first planning."""
        prm = env.unwrapped.params
        geom = {"headland_width": prm.crop.headland_width, "row_spacing": prm.crop.row_spacing,
                "n_lanes": prm.crop.n_lanes}
        veh = ({"L": prm.vehicle.L, "delta_max_deg": prm.vehicle.delta_max_deg, "tau_v": prm.vehicle.tau_v,
                "tau_delta": prm.vehicle.tau_delta} if self.veh else None)
        segs = tracker.segs or []
        length = sum(float(np.sum(np.hypot(*np.diff(s[0][:, :2], axis=0).T))) for s in segs)
        x = features(geom, veh, tracker.margin_used, len(segs), length)
        return "rl" if bool(self.choose_rl(x)[0]) else "classical"


THRS = np.round(np.arange(-0.3, 0.31, 0.05), 2)


def cv(X, yc, yr, veh, k=5, seed=0, l2=1.0):
    """Expected success of the selector for each threshold, by cross-validation (k folds)."""
    idx = np.random.default_rng(seed).permutation(len(X))
    val = np.zeros(len(THRS))
    for f in range(k):
        te = idx[f::k]
        tr = np.setdiff1d(idx, te)
        s = Selector.train(X[tr], yc[tr], yr[tr], 0.0, veh, l2)
        pc, pr = s.scores(X[te])
        for j, t in enumerate(THRS):
            val[j] += np.where(pr - pc > t, yr[te], yc[te]).sum()
    return val / len(X)


def main() -> None:
    for name, (cl, rl, veh) in CONDS.items():
        X, yc, yr = dataset(cl, rl, veh)
        vals = np.mean([cv(X, yc, yr, veh, seed=s) for s in range(5)], axis=0)
        j = int(np.argmax(vals))
        print(f"\n## {name}: hand-over {yc.mean():.1%}, learned {yr.mean():.1%}, "
              f"max ceiling {np.maximum(yc, yr).mean():.1%}")
        print("  cross-validation (threshold: success) " + ", ".join(f"{t:+.2f}: {v:.1%}" for t, v in zip(THRS, vals)))
        sel = Selector.train(X, yc, yr, float(THRS[j]), veh)
        frac = sel.choose_rl(X).mean()
        print(f"  chosen threshold {THRS[j]:+.2f} -> {vals[j]:.1%} (chooses the learned policy in {frac:.0%} of the library)")
        sel.save(HERE / f"selector_{name}.json")


if __name__ == "__main__":
    main()
