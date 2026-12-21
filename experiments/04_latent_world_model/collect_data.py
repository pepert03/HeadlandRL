"""Data for the world model: E_pert (with the true mu) and F_pert (the deployable student) drive,
with per-episode exploration noise, on the TRAINING library (F_pert environment: obs + history)
and with unmodelled dynamics from level 0 to 1 (the whole range of the exam).

The full observation (467 numbers) is not stored: the 32-step history is rebuilt from each
step (base obs + mu, action) with data.py. Stored per step:
  obs19   base observation + mu (19) BEFORE the step
  next19  the same AFTER the step (the terminal observation if the episode ends)
  act     action in [-1, 1]
  collided, goal (dpos [m], dtheta [rad] after the step), term (end by collision or success), trunc (time-out)
  episode identifier; the steps of each episode are contiguous and in order

  uv run python experiments/04_latent_world_model/collect_data.py --steps 1000000 --seed 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from common import ROOT, build_env, load_config  # noqa: E402
from headland_rl.adaptation import BASE_DIM, PRIV_DIM  # noqa: E402

NOISES = (0.0, 0.1, 0.2, 0.4)  # standard deviation of the Gaussian noise, chosen at the start of each episode
D19 = BASE_DIM + PRIV_DIM


def _drivers(seed: int):
    """E_pert (obs[:19]) and F_pert (full obs) of the same seed."""
    from stable_baselines3 import PPO

    from headland_rl.adaptation import load_student

    e = PPO.load(str(ROOT / f"runs/E_pert/seed_{seed}/best_model.zip"), device="cpu")
    f = load_student(str(ROOT / f"runs/F_pert/seed_{seed}/student_best.pt"), True)
    return [lambda o: e.predict(o[:, :D19], deterministic=True)[0],
            lambda o: np.stack([f(x) for x in o])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_F_pert.yaml")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--level", type=float, default=1.0, help="maximum level of unmodelled dynamics")
    ap.add_argument("--p-random", type=float, default=0.03, help="probability of a uniform action per step")
    ap.add_argument("--n-envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0, help="seed of E_pert/F_pert and of the sampling")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    from stable_baselines3.common.vec_env import SubprocVecEnv

    torch.set_num_threads(1)
    cfg = load_config(str(ROOT / args.config))
    cfg["unmodeled_level"] = args.level
    n = args.n_envs
    venv = SubprocVecEnv([lambda r=r: build_env(cfg, 50_000 + 100 * args.seed + r) for r in range(n)])
    drivers = _drivers(args.seed)
    rng = np.random.default_rng(args.seed)
    obs = venv.reset()
    ep_ids = np.arange(n)
    nxt = n
    who = rng.integers(2, size=n)           # 0: E_pert, 1: F_pert
    sig = rng.choice(NOISES, size=n)
    T = args.steps // n
    keys = ("obs19", "next19", "act", "collided", "goal", "term", "trunc", "episode", "driver", "noise")
    buf = {k: [] for k in keys}
    for t in range(T):
        a = np.zeros((n, 2), np.float32)
        for d in (0, 1):
            m = who == d
            if m.any():
                a[m] = drivers[d](obs[m])
        a = np.clip(a + rng.normal(0, 1, a.shape) * sig[:, None], -1, 1)
        rnd = rng.random(n) < args.p_random
        a[rnd] = rng.uniform(-1, 1, (rnd.sum(), 2))
        nobs, _, dones, infos = venv.step(a)
        nx = nobs[:, :D19].copy()
        term = np.zeros(n, bool)
        trunc = np.zeros(n, bool)
        for i, inf in enumerate(infos):
            if dones[i]:
                nx[i] = inf["terminal_observation"][:D19]
                trunc[i] = bool(inf.get("TimeLimit.truncated", False)) or bool(inf.get("timeout", False))
                term[i] = not trunc[i]
        buf["obs19"].append(obs[:, :D19].astype(np.float32))
        buf["next19"].append(nx.astype(np.float32))
        buf["act"].append(a.astype(np.float32))
        buf["collided"].append(np.array([bool(i["collided"]) for i in infos]))
        buf["goal"].append(np.array([[i["dpos"], np.radians(i["dtheta_deg"])] for i in infos], np.float32))
        buf["term"].append(term)
        buf["trunc"].append(trunc)
        buf["episode"].append(ep_ids.copy())
        buf["driver"].append(who.copy())
        buf["noise"].append(sig.astype(np.float32))
        for i in np.flatnonzero(dones):
            ep_ids[i] = nxt
            nxt += 1
            who[i] = rng.integers(2)
            sig[i] = rng.choice(NOISES)
        obs = nobs
        if (t + 1) % max(T // 10, 1) == 0:
            print(f"  {(t + 1) * n}/{T * n} steps, {nxt} episodes", flush=True)
    venv.close()
    # (T, n, ...) -> (n, T, ...) -> contiguous per environment, so each episode is contiguous and in order
    data = {k: np.swapaxes(np.stack(v), 0, 1).reshape(T * n, *np.stack(v).shape[2:]) for k, v in buf.items()}
    # the last episode of each environment is cut off: it is marked as truncated
    last = np.r_[data["episode"][1:] != data["episode"][:-1], True]
    data["trunc"] |= last & ~data["term"]
    out = args.out or str(ROOT / f"data/world/data_seed{args.seed}.npz")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    ends = data["term"] | data["trunc"]
    print(f"-> {out}: {len(data['act'])} steps, {ends.sum()} episodes, "
          f"{data['collided'][ends].mean():.1%} end in a collision, {data['collided'].mean():.3%} steps with a collision")


if __name__ == "__main__":
    main()
