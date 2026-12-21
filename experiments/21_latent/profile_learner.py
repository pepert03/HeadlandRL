"""How long each part of a learner update takes (experiment 21), without drivers.

  python experiments/21_latent/profile_learner.py --device cuda --width 512
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from train_latent import ReplayBuffer
from tdmpc import Agent, Cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--capacity", type=int, default=3_000_000)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    disp = args.device
    sinc = torch.cuda.synchronize if disp == "cuda" else (lambda: None)
    cfg = Cfg(latent=args.width, hidden=args.width, action_repeat=5, gamma=0.995 ** 5, residual=True, w_end=5.0)
    ag = Agent(cfg).to(disp)
    ag.prepare()
    rng = np.random.default_rng(0)
    mem = ReplayBuffer(args.capacity, cfg.obs_dim)
    m = args.capacity // 2
    mem.add({"o": rng.normal(size=(m, 19)).astype(np.float32), "a": rng.uniform(-1, 1, (m, 2)).astype(np.float32),
               "r": rng.normal(size=m).astype(np.float32), "o2": rng.normal(size=(m, 19)).astype(np.float32),
               "done": (rng.random(m) < 0.01).astype(np.float32), "cut": (rng.random(m) < 0.02).astype(np.float32)})
    for _ in range(30):  # warm-up
        ag.update(*mem.sample(cfg.batch, cfg.horizon, rng, disp))
    sinc()
    t_m = t_a = 0.0
    for _ in range(args.n):
        t0 = time.perf_counter()
        batch = mem.sample(cfg.batch, cfg.horizon, rng, disp)
        sinc()
        t1 = time.perf_counter()
        ag.update(*batch)
        sinc()
        t_m, t_a = t_m + t1 - t0, t_a + time.perf_counter() - t1
    print(f"{disp}, width {args.width}, {args.threads} threads: sample {1000 * t_m / args.n:.2f} ms, "
          f"update {1000 * t_a / args.n:.2f} ms -> {args.n / (t_m + t_a):.0f} upd/s", flush=True)
    t0 = time.perf_counter()
    for _ in range(20):
        torch.save({**ag.weights(), "version": 0}, "/tmp/_perfil_pesos.pt" if Path("/tmp").exists() else "_perfil_pesos.pt")
    print(f"publish weights: {1000 * (time.perf_counter() - t0) / 20:.1f} ms", flush=True)
    if disp == "cuda":
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            for _ in range(20):
                ag.update(*mem.sample(cfg.batch, cfg.horizon, rng, disp))
            sinc()
        print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=14, max_name_column_width=40))




def timestamps(folder: str) -> None:
    """The cost of checking the timestamp of every data file (what the learner used to do every 100 steps)."""
    import glob
    import os

    for _ in range(2):
        t0 = time.perf_counter()
        f = sorted(glob.glob(os.path.join(folder, "*.npz")), key=os.path.getmtime)
        print(f"list and timestamp {len(f)} files: {time.perf_counter() - t0:.2f} s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--fechas":
        timestamps(sys.argv[2])
    else:
        main()
