"""Fine-tuning a world model with driving logs (experiment 34), without driving any more.

Starts from an already trained model and performs updates with the logs recorded in the new physics
(record.py), mixed in equal parts with simulation data from the training conditions so that it does not
forget what it knew. Two variants:
  m  world model only: the next-latent prediction, the reward and the termination are learned. The encoder,
     the memory, the value and the policy are not touched, so the latent keeps meaning the same to them
  t  everything: the full training update, including the value and the policy, with those same data

From the logs, the first recorded data are used until `--minutes` is reached. The last fifth is held out: it is
not learned from and serves to choose, without any label, which update to keep (the one with the lowest
world-model loss on those held-out logs; update 0 is the untouched model).

  uv run python experiments/34_latent_new_physics/finetune.py --model runs/latent31/seed_0/model.pt \
      --logs runs/latent34/logs/mjb --sim runs/latent34/logs/sim --minutes 30 --variant m \
      --out runs/latent34/m30/seed_0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/21_latent"))

FIELDS = ("o", "a", "r", "o2", "done", "cut", "m", "step")
DT_DEC = 0.5
FROZEN_M = ("enc", "mem_gru", "mem_end", "aux", "vis", "Q", "pi")  # variant m: what is not touched


def episodes(folder: Path) -> list[dict]:
    """The recorded episodes, in the order in which they would have been recorded: the first of each process, then
    the second of each... (the processes drive at the same time)."""
    per_proc = []
    for f in sorted(folder.glob("reg_*.npz")):
        d = dict(np.load(f))
        if "done" not in d and "fin" in d:  # logs written before the code was translated
            d["done"] = d.pop("fin")
        if len(d["r"]) == 0:
            continue
        ends = np.flatnonzero(d["cut"] > 0.5) + 1
        starts = np.concatenate([[0], ends[:-1]])
        per_proc.append([{c: d[c][i:j] for c in FIELDS} for i, j in zip(starts, ends)])
    if not per_proc:
        raise SystemExit(f"no logs in {folder}")
    return [p[i] for i in range(max(len(p) for p in per_proc)) for p in per_proc if i < len(p)]


def truncate(eps: list[dict], minutes: float) -> list[dict]:
    out, n = [], 0
    for e in eps:
        if n * DT_DEC >= minutes * 60.0:
            break
        out.append(e)
        n += len(e["r"])
    return out


def split(eps: list[dict]) -> tuple[list[dict], list[dict]]:
    """(to learn from, held out): the last fifth of the episodes, at least one."""
    k = max(int(round(0.2 * len(eps))), 1)
    assert len(eps) > k, "at least 2 episodes are needed"
    return eps[:-k], eps[-k:]


def memory(eps: list[dict], obs_dim: int, mem: int):
    from train_latent import ReplayBuffer

    n = sum(len(e["r"]) for e in eps)
    M = ReplayBuffer(n, obs_dim, mem)
    M.add({c: np.concatenate([e[c] for e in eps]) for c in FIELDS})
    return M


def merge(a, b):
    """Two ReplayBuffer.sample batches into one: the first 6 pieces are (H, B, ...); the memory, (B, ...)."""
    import torch

    return tuple(torch.cat([x, y], 1 if i < 6 else 0) for i, (x, y) in enumerate(zip(a, b)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--logs", required=True, help="folder with the logs from the new physics")
    ap.add_argument("--sim", required=True, help="folder with simulation data from the training conditions")
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--variant", required=True, choices=["m", "t"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-updates", type=int, default=3000)
    ap.add_argument("--every", type=int, default=250, help="how many updates between checks on the held-out logs")
    ap.add_argument("--lr-scale", type=float, default=1.0 / 3.0, help="learning rate relative to the training one")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    import torch

    from tdmpc import Agent

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, 34])
    t_ini = time.time()

    ag = Agent.load(str(ROOT / args.model))
    ag.train()
    c = ag.cfg
    assert c.mem and not c.local_map, "intended for the models with memory and without map (experiment 31)"
    lr0 = c.lr
    c.lr = lr0 * args.lr_scale
    ag.prepare()  # fresh optimisers: the fine-tuning does not inherit the training momentum
    c.lr = lr0
    if args.variant == "m":
        for name in FROZEN_M:
            if hasattr(ag, name):
                for p in getattr(ag, name).parameters():
                    p.requires_grad_(False)

    eps = truncate(episodes(ROOT / args.logs), args.minutes)
    train_eps, held_eps = split(eps)
    M_log, M_held = memory(train_eps, c.obs_dim, c.mem), memory(held_eps, c.obs_dim, c.mem)
    M_sim = memory(episodes(ROOT / args.sim), c.obs_dim, c.mem)
    minutes = lambda e: sum(len(x["r"]) for x in e) * DT_DEC / 60.0  # noqa: E731
    print(f"logs: {len(eps)} episodes, {minutes(eps):.1f} min ({minutes(train_eps):.1f} to learn from, "
          f"{minutes(held_eps):.1f} held out); simulation: {M_sim.n * DT_DEC / 60.0:.0f} min", flush=True)

    rng_held = np.random.default_rng([args.seed, 3434])
    batches_held = [M_held.sample(c.batch, c.horizon, rng_held) for _ in range(8)]  # always the same ones
    batches_sim = [M_sim.sample(c.batch, c.horizon, rng_held) for _ in range(8)]

    def evaluate(batches) -> dict:
        r = [ag.update(*batch, evaluate=True) for batch in batches]
        return {k: float(np.mean([x[k] for x in r])) for k in r[0]}

    curve = [{"act": 0, "heldout": evaluate(batches_held), "sim": evaluate(batches_sim)}]
    best = (curve[0]["heldout"]["world"], 0, copy.deepcopy(ag.state_dict()), ag.scale.v)
    B = c.batch // 2
    for i in range(1, args.max_updates + 1):
        batch = merge(M_log.sample(B, c.horizon, rng), M_sim.sample(c.batch - B, c.horizon, rng))
        ag.update(*batch, world=(args.variant == "m"))
        if i % args.every == 0:
            curve.append({"act": i, "heldout": evaluate(batches_held), "sim": evaluate(batches_sim)})
            p = curve[-1]["heldout"]["world"]
            print(f"  {i}: held out {p:.4f} (before {curve[0]['heldout']['world']:.4f}), simulation "
                  f"{curve[-1]['sim']['world']:.4f}", flush=True)
            if p < best[0]:
                best = (p, i, copy.deepcopy(ag.state_dict()), ag.scale.v)

    ag.load_state_dict(best[2])
    ag.scale.v = best[3]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    info = {"model": args.model, "logs": args.logs, "variant": args.variant, "minutes": args.minutes,
            "episodes": len(eps), "minutes_train": minutes(train_eps), "minutes_heldout": minutes(held_eps),
            "chosen": best[1], "max_act": args.max_updates, "lr_scale": args.lr_scale, "curve": curve,
            "seconds": time.time() - t_ini}
    torch.save({**ag.weights(), "version": best[1], "finetune": {k: v for k, v in info.items() if k != "curve"}},
               out / "model.pt")
    (out / "finetune.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"-> {args.out}/model.pt: chosen update {best[1]} of {args.max_updates}; loss on the held-out logs "
          f"{curve[0]['heldout']['world']:.4f} -> {best[0]:.4f}; {time.time() - t_ini:.0f} s", flush=True)


if __name__ == "__main__":
    main()
