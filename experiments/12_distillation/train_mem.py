"""Trains the distilled network with memory (memory.py) with the data from collect.py.

Like train_latent.py, but the network also sees the 32-step history and also learns the planner's mode
(following a policy, stopped or recovering) as an auxiliary objective. Needs data collected with the version of
collect.py that stores the executed command and the mode (fields A and mode).

  uv run python experiments/12_distillation/train_mem.py --data runs/distilled/m256/data/iter_*.npz \
      --out runs/distilled/m256/iter_1/best_model.pt
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from train_latent import loss_value  # noqa: E402
from memory import MemoryNetwork, save, windows  # noqa: E402

from headland_rl.adaptation import BASE_DIM  # noqa: E402


def load_data(patterns: list[str]):
    X, Y, A, M, ep_ids, t, n_ep = [], [], [], [], [], [], 0
    for f in sorted(p for pat in patterns for p in glob.glob(pat)):
        d = np.load(f)
        assert "A" in d.files, f"{f}: collected without the executed command; it must be collected again"
        X.append(d["X"])
        Y.append(d["Y"])
        A.append(d["A"])
        M.append(d["mode"])
        ep_ids.append(np.repeat(np.arange(len(d["lens"])) + n_ep, d["lens"]))
        t.append(np.concatenate([np.arange(n) for n in d["lens"]]))
        n_ep += len(d["lens"])
        print(f"  {f}: {len(d['lens'])} episodes, {len(d['X'])} steps, success {d['ok'].mean():.1%}", flush=True)
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(A), np.concatenate(M), np.concatenate(ep_ids),
            np.concatenate(t), n_ep)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--arch", default="256,256")
    ap.add_argument("--hist", type=int, default=32)
    ap.add_argument("--latent", type=int, default=32)
    ap.add_argument("--w-mode", type=float, default=0.2, help="weight of the auxiliary objective (planner mode)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)
    X, Y, A, M, ep_ids, t, n_ep = load_data(args.data)
    rows = np.concatenate([X[:, :BASE_DIM], A], axis=1).astype(np.float32)  # (base obs, executed command)
    val_ep = rng.choice(n_ep, size=max(n_ep // 10, 1), replace=False)
    is_val = np.isin(ep_ids, val_ep)
    i_tr, i_va = np.flatnonzero(~is_val), np.flatnonzero(is_val)
    print(f"{n_ep} episodes, {len(X)} steps ({len(i_va)} for validation); modes: "
          f"{np.bincount(M, minlength=3) / len(M)}", flush=True)

    net = MemoryNetwork(args.hist, args.latent, tuple(int(v) for v in args.arch.split(",")))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    batch = min(args.batch, len(i_tr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs * max(len(i_tr) // batch, 1))

    def tensores(idx):
        return (torch.as_tensor(X[idx]), torch.as_tensor(windows(rows, t, idx, args.hist)),
                torch.as_tensor(Y[idx]), torch.as_tensor(M[idx], dtype=torch.long))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    best, hist, t0 = float("inf"), [], time.time()
    for e in range(args.epochs):
        net.train()
        perm = rng.permutation(i_tr)
        tot = 0.0
        for i in range(0, len(perm) - batch + 1, batch):
            x, h, y, m = tensores(perm[i:i + batch])
            pa, pm = net(x, h)
            loss = loss_value(pa, y) + args.w_mode * F.cross_entropy(pm, m)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        net.eval()
        lv, abs_err, hit, n = 0.0, np.zeros(2), 0.0, 0
        with torch.no_grad():
            for i in range(0, len(i_va), 8192):
                x, h, y, m = tensores(i_va[i:i + 8192])
                pa, pm = net(x, h)
                k = len(y)
                lv += loss_value(pa, y).item() * k
                abs_err += (pa.clamp(-1, 1) - y).abs().mean(0).numpy() * k
                hit += (pm.argmax(1) == m).float().mean().item() * k
                n += k
        lv, abs_err, hit = lv / n, abs_err / n, hit / n
        row = {"epoch": e, "train": tot / max(len(i_tr) // batch, 1), "validation": lv,
                "diff_speed": float(abs_err[0]), "diff_steering": float(abs_err[1]), "mode_accuracy": hit}
        hist.append(row)
        if lv < best:
            best = lv
            save(out, net, {"args": vars(args)})
        if e % 5 == 0 or e == args.epochs - 1:
            print(f"  epoch {e}: train {row['train']:.4f}, validation {lv:.4f}, mean difference speed "
                  f"{abs_err[0]:.3f} steering {abs_err[1]:.3f}, mode correct {hit:.1%} ({time.time() - t0:.0f} s)", flush=True)
    (out.parent / "training.json").write_text(json.dumps(
        {"args": vars(args), "episodes": n_ep, "steps": int(len(X)), "best_validation": best, "history": hist},
        indent=1))
    print(f"-> {out} (validation {best:.4f})")


if __name__ == "__main__":
    main()
