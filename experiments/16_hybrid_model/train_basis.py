"""Trains the learned basis of the correction (experiment 16, part B). Without labels: predict the next step.

  uv run python experiments/16_hybrid_model/train_basis.py --data runs/modelo16/data.npz --out runs/modelo16/base.npz

Each perturbed vehicle in the data (family.py) is a task. In each one the first n steps are taken as "what has been
seen", the coefficients are fitted with them in closed form (the same Bayesian regression used while driving) and
the next 40 steps must be predicted well, with their uncertainty (Gaussian likelihood). What is learned is the two
networks that give the basis functions, the prior precision of their coefficients and the tolerance of each
regression (never below the filter's). The 7 hand-written functions and their priors are not touched.

At the end it compares, on held-out vehicles, the one-step prediction error: without correction, with today's
correction (hand-written functions only) and with the learned basis.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import N_ZA, N_ZK, NPZ_KEY, REGIMES, SIGMA0, Base  # noqa: E402
from identifier import PRIOR_POS, PRIOR_HEADING  # noqa: E402

DT, VN = 0.1, 0.83
N_TARGET = 40  # steps to predict after what has been seen
CONTEXTS = (0, 5, 10, 20, 40, 80, 120)


class BasisModel(nn.Module):
    def __init__(self, k: int = 12, hidden: int = 32, sigma_free: bool = False):
        super().__init__()
        self.k, self.sigma_free = k, sigma_free
        self.red_k = nn.Sequential(nn.Linear(N_ZK, hidden), nn.Tanh(), nn.Linear(hidden, k), nn.Tanh())
        self.red_a = nn.Sequential(nn.Linear(N_ZA, hidden), nn.Tanh(), nn.Linear(hidden, k), nn.Tanh())
        # log of the prior precision of the learned coefficients (they start small: deviation 0.03-0.1)
        self.lp = nn.ParameterDict({"pos": nn.Parameter(torch.full((2 * k,), 6.0)),
                                    "heading": nn.Parameter(torch.full((k,), 8.0)),
                                    "v": nn.Parameter(torch.full((N_ZA + k,), 5.0)),
                                    "d": nn.Parameter(torch.full((N_ZA + k,), 5.0))})
        # tolerance = filter x (1 + softplus): never below the filter's. With sigma_free, filter x exp:
        # it can go as low as the data say (the floor meant that fitting better was hardly rewarded)
        self.ls = nn.ParameterDict({r: nn.Parameter(torch.tensor(0.0 if sigma_free else -3.0)) for r in REGIMES})
        self.register_buffer("hand_pos", torch.tensor(1.0 / PRIOR_POS ** 2))
        self.register_buffer("hand_heading", torch.tensor(1.0 / PRIOR_HEADING ** 2))

    def sigma(self, r: str) -> torch.Tensor:
        if self.sigma_free:
            return SIGMA0[r] * torch.exp(self.ls[r])
        return SIGMA0[r] * (1.0 + nn.functional.softplus(self.ls[r]))

    def prior(self, r: str) -> torch.Tensor:
        p = torch.exp(self.lp[r])
        return torch.cat([self.hand_pos, p]) if r == "pos" else torch.cat([self.hand_heading, p]) if r == "heading" else p

    def design_matrices(self, za, zk, Y, M, hand: bool = False):
        """{regression: (X, y, m)} for a batch (B, T, .). With hand=True, only the hand-written functions (position and heading)."""
        v = zk[..., 0] * VN
        av, tg, s, c, z = v.abs(), zk[..., 1], zk[..., 2], zk[..., 3], torch.zeros_like(v)
        lon = torch.stack([DT * v, z, DT * av * c, DT * av * s], -1)
        lat = torch.stack([z, DT * v, -DT * av * s, DT * av * c], -1)
        yaw = torch.stack([DT * v, DT * v * tg, DT * av], -1)
        if not hand:
            f = (DT * v)[..., None] * self.red_k(zk)
            zero = torch.zeros_like(f)
            lon, lat, yaw = torch.cat([lon, f, zero], -1), torch.cat([lat, zero, f], -1), torch.cat([yaw, f], -1)
        out = {"pos": (torch.cat([lon, lat], 1), torch.cat([Y[..., 2], Y[..., 3]], 1), torch.cat([M, M], 1)),
               "heading": (yaw, Y[..., 4], M)}
        if not hand:
            fa = torch.cat([za, self.red_a(za)], -1)
            out["v"], out["d"] = (fa, Y[..., 0], M), (fa, Y[..., 1], M)
        return out

    def predict(self, r: str, X, y, m_ctx, hand: bool = False):
        """Predictive mean and variance of each row, fitting with the rows of m_ctx."""
        sig = torch.tensor(SIGMA0[r]) if hand else self.sigma(r)
        prior_w = (self.hand_pos if r == "pos" else self.hand_heading) if hand else self.prior(r)
        Xc = X * m_ctx[..., None]
        A = Xc.transpose(1, 2) @ Xc / sig ** 2 + torch.diag(prior_w)
        L = torch.linalg.cholesky(A)
        w = torch.cholesky_solve((Xc.transpose(1, 2) @ (y * m_ctx)[..., None]) / sig ** 2, L)
        mu = (X @ w)[..., 0]
        var = sig ** 2 + (X * torch.cholesky_solve(X.transpose(1, 2), L).transpose(1, 2)).sum(-1)
        return mu, var

    def export(self) -> dict:
        g = lambda t: t.detach().double().numpy()  # noqa: E731
        k, a = self.red_k, self.red_a
        out = {"K1": g(k[0].weight).T, "k1": g(k[0].bias), "K2": g(k[2].weight).T, "k2": g(k[2].bias),
               "A1": g(a[0].weight).T, "a1": g(a[0].bias), "A2": g(a[2].weight).T, "a2": g(a[2].bias)}
        out.update({f"prior_{NPZ_KEY[r]}": g(torch.exp(self.lp[r])) for r in REGIMES})
        # while driving the filter's tolerance is always used, never a smaller one: the one learned without a floor
        # only serves to train the functions and their priors
        out.update({f"sigma_{NPZ_KEY[r]}": np.maximum(g(self.sigma(r)), SIGMA0[r]) for r in REGIMES})
        out.update({f"sigma_entreno_{NPZ_KEY[r]}": g(self.sigma(r)) for r in REGIMES})
        return out


def masks(M: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """What has been seen (the first n valid steps... in order) and what must be predicted (the next OBJ)."""
    t = torch.arange(M.shape[1])[None]
    return (M & (t < n)).double(), (M & (t >= n) & (t < n + N_TARGET)).double()


def loss_value(mod: BasisModel, batch, n: int) -> torch.Tensor:
    za, zk, Y, M = batch
    ctx, obj = masks(M, n)
    tot = 0.0
    for r, (X, y, _) in mod.design_matrices(za, zk, Y, M).items():
        mc, mo = (torch.cat([ctx, ctx], 1), torch.cat([obj, obj], 1)) if r == "pos" else (ctx, obj)
        mu, var = mod.predict(r, X, y, mc)
        nll = 0.5 * (torch.log(var) + (y - mu) ** 2 / var)
        tot = tot + (nll * mo).sum() / mo.sum().clamp(min=1.0)
    return tot


@torch.no_grad()
def evaluate(mod: BasisModel, batch, n: int) -> dict:
    """Root-mean-square one-step prediction error, in the units of each residual, and fraction of steps
    within the 90 % predictive interval: without correction, with the hand-written functions and with the learned basis."""
    za, zk, Y, M = batch
    ctx, obj = masks(M, n)
    out = {}
    for name, hand in (("hand", True), ("base", False)):
        for r, (X, y, _) in mod.design_matrices(za, zk, Y, M, hand=hand).items():
            mc, mo = (torch.cat([ctx, ctx], 1), torch.cat([obj, obj], 1)) if r == "pos" else (ctx, obj)
            mu, var = mod.predict(r, X, y, mc, hand=hand)
            k = mo.sum().clamp(min=1.0)
            out[name, r] = (float(torch.sqrt(((y - mu) ** 2 * mo).sum() / k)),
                              float((((y - mu).abs() < 1.645 * var.sqrt()) * mo).sum() / k))
            out["nothing", r] = (float(torch.sqrt((y ** 2 * mo).sum() / k)), float("nan"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="runs/modelo16/data.npz")
    ap.add_argument("--out", default="runs/modelo16/base.npz")
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--iter", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--free-sigma", action="store_true", help="no floor on the tolerance during training")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(args.seed)
    torch.set_default_dtype(torch.float64)
    rng = np.random.default_rng(args.seed)
    with np.load(ROOT / args.data) as f:
        D = [torch.tensor(f[k], dtype=torch.float64) for k in ("za", "zk", "Y")] + [torch.tensor(f["M"])]
    N = len(D[0])
    perm = rng.permutation(N)
    n_val = max(N // 10, 1)
    val, tr = perm[:n_val], perm[n_val:]
    mod = BasisModel(args.k, sigma_free=args.free_sigma)
    opt = torch.optim.Adam(mod.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.iter)
    print(f"{N} vehicles ({len(tr)} for training, {n_val} held out), {int(D[3].sum())} steps", flush=True)
    for it in range(args.iter):
        idx = torch.as_tensor(rng.choice(tr, args.batch, replace=False))
        loss = loss_value(mod, [d[idx] for d in D], int(rng.choice(CONTEXTS)))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(mod.parameters(), 10.0)
        opt.step()
        sched.step()
        if it % max(args.iter // 10, 1) == 0 or it == args.iter - 1:
            with torch.no_grad():
                lv = np.mean([float(loss_value(mod, [d[val[:512]] for d in D], n)) for n in CONTEXTS])
            print(f"  iteration {it}: loss {float(loss):.3f}, held out {lv:.3f}", flush=True)
    weights = mod.export()
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **weights)
    # check: the functions of the exported model (numpy) are those of torch
    b = Base(DT, VN, weights)
    za, zk = D[0][val[:4]].numpy(), D[1][val[:4]].numpy()
    X = mod.design_matrices(D[0][val[:4]], D[1][val[:4]], D[2][val[:4]], D[3][val[:4]])
    assert np.allclose(b.f_kin(zk)[2], X["heading"][0].detach().numpy(), atol=1e-9)
    assert np.allclose(b.f_act(za), X["v"][0].detach().numpy(), atol=1e-9)
    print("\nTolerances during training: " + ", ".join(f"{r} {float(weights[f'sigma_entreno_{NPZ_KEY[r]}']):.4g} (filter {SIGMA0[r]})"
                                                       for r in REGIMES))
    print("\nOne-step prediction error on held-out vehicles (root-mean-square error; in brackets, "
          "steps within the 90 % interval)\n")
    print("| Steps seen | Residual | No correction | Today's correction | Learned basis |")
    print("|---|---|---|---|---|")
    batch = [d[val] for d in D]
    for n in (0, 20, 80):
        e = evaluate(mod, batch, n)
        for r in REGIMES:
            today = f"{e['hand', r][0]:.4g} ({100 * e['hand', r][1]:.0f} %)" if ("hand", r) in e else "–"
            print(f"| {n} | {r} | {e['nothing', r][0]:.4g} | {today} | {e['base', r][0]:.4g} ({100 * e['base', r][1]:.0f} %) |")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
