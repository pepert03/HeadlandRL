"""Trains the distilled network with the data from collect.py (experiment 12).

Supervised learning: the network receives the same as a pool policy (19 numbers) and learns the planner's
action. It is saved in the format of an SB3 PPO policy, so it works as is wherever an E_pert oracle works:
exam (scripts/evaluate_regimes.py with `distilled:`), or as one more policy in the pool.

The error does not count when the expert asks for a limit (+-1) and the network overshoots in the same direction:
the action is clipped anyway. Validates with 10 % of the episodes (held out whole) and keeps the best epoch.

  uv run python experiments/12_distillation/train_student.py --data runs/distilled/piloto/data/iter_*.npz \
      --out runs/distilled/piloto/iter_1/best_model.zip
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def load(patterns: list[str]):
    X, Y, ep_ids, n_ep = [], [], [], 0
    for f in sorted(p for pat in patterns for p in glob.glob(pat)):
        d = np.load(f)
        X.append(d["X"])
        Y.append(d["Y"])
        ep_ids.append(np.repeat(np.arange(len(d["lens"])) + n_ep, d["lens"]))
        n_ep += len(d["lens"])
        print(f"  {f}: {len(d['lens'])} episodes, {len(d['X'])} steps, success {d['ok'].mean():.1%}", flush=True)
    return np.concatenate(X), np.concatenate(Y), np.concatenate(ep_ids), n_ep


def loss_value(prediction: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    err = prediction - y
    err = torch.where(y >= 0.999, torch.clamp(err, max=0.0), err)  # the expert asks for the limit: overshooting is no error
    err = torch.where(y <= -0.999, torch.clamp(err, min=0.0), err)
    return (err ** 2).mean()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--config", default="configs/train_E_pert.yaml", help="defines the observation and the action")
    ap.add_argument("--arch", default="256,256", help="hidden layers; with 64,64 the network fits in the experiment 10 pool")
    ap.add_argument("--init", default=None, help="policy (.zip) to start from (same architecture)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from stable_baselines3 import PPO

    from headland_rl.config import build_env, load_config

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    X, Y, ep_ids, n_ep = load(args.data)
    val_ep = rng.choice(n_ep, size=max(n_ep // 10, 1), replace=False)
    val = np.isin(ep_ids, val_ep)
    Xt, Yt = torch.as_tensor(X[~val]), torch.as_tensor(Y[~val])
    Xv, Yv = torch.as_tensor(X[val]), torch.as_tensor(Y[val])
    print(f"{n_ep} episodes, {len(X)} steps ({int(val.sum())} for validation)", flush=True)

    env = build_env(load_config(args.config))
    assert env.observation_space.shape[0] == X.shape[1], (env.observation_space.shape, X.shape)
    arch = [int(v) for v in args.arch.split(",")]
    if args.init:
        model = PPO.load(args.init, env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, seed=args.seed, device="cpu", use_sde=True, sde_sample_freq=8,
                    policy_kwargs={"net_arch": arch, "log_std_init": -1.0})
    pol = model.policy
    params = list(pol.mlp_extractor.policy_net.parameters()) + list(pol.action_net.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    args.batch = min(args.batch, len(Xt))  # with very little data (tests), a single batch
    steps = args.epochs * max(len(Xt) // args.batch, 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def net(x: torch.Tensor) -> torch.Tensor:
        return pol.action_net(pol.mlp_extractor.forward_actor(x))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, hist, t0 = float("inf"), [], time.time()
    for e in range(args.epochs):
        pol.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[i:i + args.batch]
            loss = loss_value(net(Xt[b]), Yt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        pol.eval()
        with torch.no_grad():
            pv = net(Xv)
            lv = loss_value(pv, Yv).item()
            abs_err = (pv.clamp(-1, 1) - Yv).abs()
        row = {"epoch": e, "train": tot / max(len(Xt) // args.batch, 1), "validation": lv,
                "diff_speed": abs_err[:, 0].mean().item(), "diff_steering": abs_err[:, 1].mean().item()}
        hist.append(row)
        if lv < best:
            best = lv
            model.save(str(out.with_suffix("")))
        if e % 5 == 0 or e == args.epochs - 1:
            print(f"  epoch {e}: train {row['train']:.4f}, validation {lv:.4f}, mean difference "
                  f"speed {row['diff_speed']:.3f} steering {row['diff_steering']:.3f} ({time.time() - t0:.0f} s)",
                  flush=True)
    (out.parent / "training.json").write_text(json.dumps(
        {"args": vars(args), "episodes": n_ep, "steps": int(len(X)), "best_validation": best, "history": hist},
        indent=1))
    print(f"-> {out} (validation {best:.4f})")


if __name__ == "__main__":
    main()
