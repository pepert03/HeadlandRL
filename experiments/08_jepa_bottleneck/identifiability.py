"""Does a predictor of the future identify the vehicle? A cheap test before training students.

1. With the E_full oracle (which knows the 14 numbers), library episodes are driven with
   unmodelled dynamics, and the rows and the ground truth are stored.
2. A PHYSICAL predictor is trained: (14 numbers, obs at t, actions t..t+K-1) -> motion over the next K
   steps (displacement and rotation in the vehicle frame, speed, wheel angle).
3. On new episodes, gradient descent with the frozen predictor searches for the 14 numbers that
   best explain what was observed (the geometry comes from the map). If they end up close to the
   truth, predicting the motion identifies the vehicle and label-free re-fitting makes sense.
4. The same with the LATENT predictor of a JEPA v2 student (if --jepa2 is given), for comparison.

Comparisons: the centre of the range (knowing nothing) and the estimate of the F_full student (with labels).

  uv run python experiments/08_jepa_bottleneck/identifiability.py --oracle runs/E_full/seed_0/best_model.zip \\
      --student runs/F_full/seed_0/student_best.pt --jepa2 runs/F_full_jepa2/seed_0/student_best.pt
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import ACT_DIM, BASE_DIM, GEOM, ROW_DIM, load_student  # noqa: E402

K, H = 8, 32
VEH, UNM = slice(3, 7), slice(7, 14)


def collect(env, oracle, n_eps: int, seed: int, student=None, t_est: int = 100):
    """Episodes driven by the oracle (with the ground truth). Returns lists per episode."""
    eps = []
    for e in range(n_eps):
        obs, _ = env.reset(seed=seed + e)
        rows, mu, done, mu_hat = [], None, False, None
        while not done:
            mu = obs[BASE_DIM:BASE_DIM + 14].copy()
            if student is not None and len(rows) == t_est:
                mu_hat = student.estimate(obs[None])[0]
            a = oracle.predict(obs[None, :BASE_DIM + 14], deterministic=True)[0][0]
            rows.append(np.concatenate([obs[:BASE_DIM], np.clip(a, -1, 1)]).astype(np.float32))
            obs, _, te, tr, _ = env.step(a)
            done = te or tr
        rows.append(np.concatenate([obs[:BASE_DIM], np.zeros(ACT_DIM)]).astype(np.float32))
        eps.append({"rows": np.array(rows), "mu": mu, "est": mu_hat})
    return eps


def physical_windows(rows: np.ndarray, t0: int = 0, t1: int | None = None):
    """(obs_t, actions t..t+K-1, motion t+1..t+K) for each t in the segment."""
    t1 = len(rows) - K - 1 if t1 is None else min(t1, len(rows) - K - 1)
    X, A, Y = [], [], []
    for t in range(t0, t1):
        o = rows[t]
        x, y, c, s = o[0], o[1], o[2], o[3]
        fut = rows[t + 1:t + K + 1]
        dx, dy = fut[:, 0] - x, fut[:, 1] - y
        bx, by = c * dx + s * dy, -s * dx + c * dy  # in the vehicle frame at t
        th0 = np.arctan2(s, c)
        dth = np.arctan2(np.sin(np.arctan2(fut[:, 3], fut[:, 2]) - th0), np.cos(np.arctan2(fut[:, 3], fut[:, 2]) - th0))
        X.append(o[:BASE_DIM])
        A.append(rows[t:t + K, BASE_DIM:].ravel())
        Y.append(np.stack([bx, by, dth, fut[:, 4], fut[:, 5]], 1).ravel())
    if not X:  # episode too short
        return (np.zeros((0, BASE_DIM), np.float32), np.zeros((0, K * ACT_DIM), np.float32),
                np.zeros((0, K * 5), np.float32))
    return np.array(X, np.float32), np.array(A, np.float32), np.array(Y, np.float32)


class PhysPred(nn.Module):
    def __init__(self, n_mu=14):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_mu + BASE_DIM + K * ACT_DIM, 256), nn.ELU(),
                                 nn.Linear(256, 256), nn.ELU(), nn.Linear(256, K * 5))

    def forward(self, mu, x, a):
        return self.net(torch.cat([mu, x, a], 1))


def fit_mu(loss_fn, mu_geom: np.ndarray, steps: int = 300, lr: float = 0.05) -> np.ndarray:
    """Searches for the 14 numbers (in [0,1]) that minimise the error; geometry fixed from the map."""
    p = torch.zeros(14, requires_grad=True)  # sigmoid(0) = 0.5: centre of the range
    opt = torch.optim.Adam([p], lr=lr)
    g = torch.as_tensor(mu_geom[GEOM], dtype=torch.float32)
    for _ in range(steps):
        m = torch.sigmoid(p)
        m = torch.cat([g, m[GEOM.stop:]])
        loss = loss_fn(m)
        opt.zero_grad()
        loss.backward()
        opt.step()
    m = torch.sigmoid(p).detach().numpy()
    m[GEOM] = mu_geom[GEOM]
    return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--oracle", required=True)
    ap.add_argument("--student", default=None, help="F_full student (with labels), as a reference")
    ap.add_argument("--jepa2", default=None, help="JEPA v2 student of E_full: identify with its latent predictor")
    ap.add_argument("--config", default="configs/train_F_full.yaml")
    ap.add_argument("--train-eps", type=int, default=200)
    ap.add_argument("--test-eps", type=int, default=40)
    ap.add_argument("--t-window", type=int, default=100, help="observed steps used to identify (10 s)")
    ap.add_argument("--out", default=str(HERE / "results"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)

    from stable_baselines3 import PPO

    oracle = PPO.load(args.oracle, device="cpu")
    env = build_env(load_config(str(ROOT / args.config)))  # unmodelled dynamics from the config (0.5)
    student = load_student(args.student, True) if args.student else None
    train = collect(env, oracle, args.train_eps, 50_000)
    test = collect(env, oracle, args.test_eps, 90_000, student, args.t_window)
    print(f"data: {sum(len(e['rows']) for e in train)} training steps, {len(test)} test episodes",
          flush=True)

    # --- physical predictor trained with the ground truth
    Xs, As, Ys, Ms = [], [], [], []
    for e in train:
        X, A, Y = physical_windows(e["rows"])
        Xs.append(X), As.append(A), Ys.append(Y), Ms.append(np.repeat(e["mu"][None], len(X), 0))
    X, A, Y, M = map(lambda v: torch.as_tensor(np.concatenate(v)), (Xs, As, Ys, Ms))
    ystd = Y.std(0) + 1e-3
    Yn = Y / ystd
    model = PhysPred()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n = len(X)
    for it in range(6000):
        i = torch.randint(0, n, (512,))
        loss = F.mse_loss(model(M[i], X[i], A[i]), Yn[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # sensitivity: error with the truth, with the centre, with random numbers
    def phys_err(e, m, t1=None):
        Xe, Ae, Ye = physical_windows(e["rows"], 0, t1)
        mm = torch.as_tensor(m, dtype=torch.float32)[None].expand(len(Xe), -1)
        return F.mse_loss(model(mm, torch.as_tensor(Xe), torch.as_tensor(Ae)), torch.as_tensor(Ye) / ystd)

    phys_errs = {"truth": [], "centre": [], "random": []}
    rng = np.random.default_rng(0)
    for e in test:
        c = e["mu"].copy()
        c[GEOM.stop:] = 0.5
        r = e["mu"].copy()
        r[GEOM.stop:] = rng.random(14 - GEOM.stop)
        for k, m in (("truth", e["mu"]), ("centre", c), ("random", r)):
            phys_errs[k].append(float(phys_err(e, m)))
    print("physical prediction error: " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in phys_errs.items()), flush=True)

    # --- identification: search for the 14 numbers with the frozen predictor (first t_window steps)
    rows = []
    jp = load_student(args.jepa2, True) if args.jepa2 else None
    if jp is not None:
        jst = jp.student
        tgt = copy.deepcopy(jst.encoder).eval()
    for e in test:
        mu = e["mu"]
        fit = fit_mu(lambda m: _phys_loss(model, ystd, e, m, args.t_window), mu)
        none = np.where(np.arange(14) < GEOM.stop, mu, 0.5)
        none[UNM] = 0.0  # average vehicle and no unmodelled effects
        row = {"phys": fit, "center": np.where(np.arange(14) < GEOM.stop, mu, 0.5), "none": none, "true": mu}
        if e["est"] is not None:
            row["student"] = e["est"]
        if jp is not None:
            row["jepa2"] = fit_mu(lambda m: _latent_loss(jst, tgt, e, m, args.t_window), mu)
        rows.append(row)

    def err(key, sl):
        v = [np.abs(r[key][sl] - r["true"][sl]).mean() for r in rows if key in r]
        return f"{np.mean(v):.3f}" if v else "-"

    keys = [("center", "centre of the range (knowing nothing)"), ("none", "average vehicle, no unmodelled effects"), ("student", "F_full student (with labels)"),
            ("phys", "PHYSICAL prediction (no labels)"), ("jepa2", "JEPA v2 LATENT prediction (no labels)")]
    lines = [f"Identification with the first {args.t_window} steps ({args.t_window / 10:g} s), "
             f"{len(rows)} test episodes. Mean error (0 = exact, 1 = the whole range).", "",
             "| Method | Vehicle (L, max steering, delays) | Unmodelled dynamics |", "|---|---|---|"]
    for k, name in keys:
        lines.append(f"| {name} | {err(k, VEH)} | {err(k, UNM)} |")
    lines += ["", "Physical prediction error with the 14 numbers: " +
              ", ".join(f"{k} {np.mean(v):.3f}" for k, v in phys_errs.items())]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "identifiability.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def _phys_loss(model, ystd, e, m, t1):
    Xe, Ae, Ye = physical_windows(e["rows"], 0, t1)
    mm = m[None].expand(len(Xe), -1)
    return F.mse_loss(model(mm, torch.as_tensor(Xe), torch.as_tensor(Ae)), torch.as_tensor(Ye) / ystd)


def _latent_loss(jst, tgt, e, m, t1):
    """Error of the JEPA v2 latent predictor with the numbers m, over the first t1 steps."""
    rows = e["rows"]
    idx = np.arange(0, min(t1, len(rows) - K - 2))
    fut = np.zeros((len(idx), H, ROW_DIM), np.float32)
    fut[:, -K:] = rows[idx[:, None] + np.arange(1, K + 1)[None]]
    acts = torch.as_tensor(rows[idx[:, None] + np.arange(K + 1)[None], BASE_DIM:]).flatten(1)
    with torch.no_grad():
        tz = tgt(torch.as_tensor(fut))
    prediction = jst.predictor(torch.cat([m[None].expand(len(idx), -1), torch.as_tensor(rows[idx, :BASE_DIM]), acts], 1))
    return (1 - F.cosine_similarity(prediction, tz, dim=1)).mean()


if __name__ == "__main__":
    main()
