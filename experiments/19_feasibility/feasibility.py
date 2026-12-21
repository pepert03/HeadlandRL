"""Feasibility model (experiment 19): probability that an alley change can be done.

From the vineyard geometry (given by the map) and the vehicle (wheelbase and maximum steering), a small network gives
the probability that a manoeuvre of at most 5 segments exists. It is trained on randomly generated scenarios and the
label given by the classical planner (Hybrid A* with exhaustive search): nobody labels anything by hand.
While driving the real vehicle is not known; the probability is averaged over the vehicles the filter considers
plausible (rollout.py, option feasibility=<npz>).

  uv run python experiments/19_feasibility/feasibility.py --data data/eval/feasible_train_v1.json --out runs/posible19/feasibility.npz
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
N_FEATURES = 9


def features(hw, rs, nl, L, dmax, angle=0.0) -> np.ndarray:
    """Features from (headland width, alley spacing, alleys to the goal, wheelbase, maximum steering [rad],
    row-end angle [degrees]); each argument a number or a vector. Lengths are divided by the minimum turning
    radius, which is what decides whether the manoeuvre fits."""
    hw, rs, nl, L, dmax, angle = np.broadcast_arrays(*[np.asarray(a, float) for a in (hw, rs, nl, L, dmax, angle)])
    r = L / np.tan(dmax)
    return np.stack([hw / r, rs * nl / r, rs / r, nl, hw, rs, r, np.abs(angle) / 10.0, angle / 10.0], -1)


class FeasibilityModel:
    """The exported network: two hidden tanh layers and a sigmoid output."""

    def __init__(self, weights: dict):
        self.p = {k: np.asarray(v, float) for k, v in weights.items()}

    @classmethod
    def load(cls, path: str | Path) -> "FeasibilityModel":
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def prob(self, hw, rs, nl, L, dmax, angle=0.0) -> np.ndarray:
        p = self.p
        z = (features(hw, rs, nl, L, dmax, angle) - p["mu"]) / p["sd"]
        h = np.tanh(np.tanh(z @ p["W1"] + p["b1"]) @ p["W2"] + p["b2"])
        return 1.0 / (1.0 + np.exp(-(h @ p["W3"] + p["b3"])[..., 0]))

    def prob_filter(self, crop, pf) -> float:
        """Probability that the episode's manoeuvre is feasible, averaged over the filter's vehicles
        (each particle with its weight). `crop`: CropParams from the map."""
        L = pf.lo[0] + pf.U[:, 0] * pf.w[0]
        dmax = np.radians(pf.lo[1] + pf.U[:, 1] * pf.w[1])
        return float(pf.weights() @ self.prob(crop.headland_width, crop.row_spacing, crop.n_lanes, L, dmax,
                                            getattr(crop, "end_angle_deg", 0.0)))


def load_scenarios(paths: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(features, feasible) of the scenarios with a reliable label (those that exhausted the planner's budget
    without closing the search do not count)."""
    X, y = [], []
    for f in paths:
        for s in json.load(open(ROOT / f, encoding="utf-8"))["scenarios"]:
            if not s.get("label_exhaustive", True):
                continue
            v, c = s["params"]["vehicle"], s["params"]["crop"]
            X.append(features(c["headland_width"], c["row_spacing"], c["n_lanes"], v["L"],
                            math.radians(v["delta_max_deg"]), c.get("end_angle_deg", 0.0)))
            y.append(float(s["feasible"]))
    return np.array(X), np.array(y)


def train_latent(X: np.ndarray, y: np.ndarray, seed: int = 0, hidden: int = 32, epochs: int = 300,
             lr: float = 3e-3, weight_decay: float = 1e-4) -> dict:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z, t = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(N_FEATURES, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                        nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        perm = torch.randperm(len(Z), generator=g)
        for i in range(0, len(Z), 256):
            j = perm[i:i + 256]
            loss = nn.functional.binary_cross_entropy_with_logits(net(Z[j])[:, 0], t[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    n = lambda a: a.detach().double().numpy()  # noqa: E731
    return {"mu": mu, "sd": sd, "W1": n(net[0].weight).T, "b1": n(net[0].bias), "W2": n(net[2].weight).T,
            "b2": n(net[2].bias), "W3": n(net[4].weight).T, "b3": n(net[4].bias)}


def report(m: FeasibilityModel, X: np.ndarray, y: np.ndarray, name: str) -> None:
    p = m.prob(X[:, 4], X[:, 5], X[:, 3], 1.0, np.arctan(1.0 / X[:, 6]), X[:, 8] * 10.0)  # undoes the features
    y = y.astype(bool)
    print(f"\n**{name}:** {len(y)} scenarios, {int(y.sum())} feasible. Accuracy with threshold 0.5: "
          f"{100 * ((p > 0.5) == y).mean():.1f} %.\n")
    print("| Threshold | Infeasible below | Feasible below |")
    print("|---|---|---|")
    for u in (0.1, 0.2, 0.3, 0.5, 0.7):
        print(f"| {u} | {int(((p < u) & ~y).sum())} of {int((~y).sum())} | {int(((p < u) & y).sum())} of {int(y.sum())} |")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/eval/feasible_train_v1.json", help="scenario files, separated by +")
    ap.add_argument("--out", default="runs/posible19/feasibility.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", default="data/eval/dev_edge_v1.json+data/eval/dev_set_v2.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    X, y = load_scenarios(args.data.split("+"))
    perm = np.random.default_rng(args.seed).permutation(len(y))
    n_val = len(y) // 10
    m = FeasibilityModel(train_latent(X[perm[n_val:]], y[perm[n_val:]], args.seed))
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **m.p)
    print(f"Trained on {len(y) - n_val} scenarios ({100 * y.mean():.0f} % feasible) -> {out}")
    report(m, X[perm[:n_val]], y[perm[:n_val]], "Held out from training")
    for f in filter(None, args.check.split("+")):
        if (ROOT / f).exists():
            report(m, *load_scenarios([f]), Path(f).stem)


if __name__ == "__main__":
    main()
