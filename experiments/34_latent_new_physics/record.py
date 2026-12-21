"""Driving logs (experiment 34): what would be recorded if the vehicle worked for a while with the model it
carries. The deployed model drives (the models together, with their stopping rule), without exploring, from the
real start of scenarios from the training library, in the physics given by the configuration.

For each decision (0.5 s) the same is saved as in training (train_latent.py): what the model sees before and after,
the command, the reward (computed with the map and the guide path, as in simulation), whether the episode ended
and the memory row (what the sensors measured). Nothing is saved that could not be recorded on a vehicle: the
vehicle's 4 parameters are masked (0.5) and nothing about the terrain is saved. When the stopping rule stops, the
episode's log is cut there (in the field, a person would take over at that point).

Experiment 35: if the model carries `trace=1`, the trace of each episode (score and imagined crashes at each
decision, and how it ended) is also saved in trazas_KK.jsonl, to calibrate the stopping rule without driving
again (experiments/35_rule_new_physics/calibrate.py).

  uv run python experiments/34_latent_new_physics/record.py --config configs/logs_mjb.yaml \
      --model "runs/latent31/seed_0/model.pt+...:plan=0:im=10:pick=min:..." --minutes 225 --processes 30 \
      --out runs/latent34/logs/mjb
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/21_latent"))

DT_DEC = 0.5  # seconds per decision (5 simulator steps of 0.1 s)


def run_episode(env, pol, K: int) -> tuple[dict, tuple]:
    """One episode driven by `pol`. Returns the transitions per decision and (completes, crashes, stopped, n)."""
    from tdmpc import trace

    b = env.unwrapped
    obs, _ = env.reset()
    rows = {c: [] for c in ("o", "a", "r", "o2", "done", "cut", "m", "step")}
    mask_obs = lambda o: np.concatenate([o[:15], np.full(4, 0.5, np.float32), o[19:]]).astype(np.float32)  # noqa: E731
    t, stopped, info = 0, 0, {"success": False, "collided": False}
    o_dec = a_dec = None
    states, gear, r_ac = [], 1, 0.0
    while True:
        decide = b._steps % K == 0
        a = np.clip(np.asarray(pol(obs), dtype=np.float32), -1, 1)
        if decide:
            stopped = int(getattr(pol, "_stopped", 0))
            if stopped:  # the rule has stopped: the log ends at the previous decision
                if rows["cut"]:
                    rows["cut"][-1] = 1.0
                break
            o_dec, a_dec, states, gear, r_ac = mask_obs(obs), a.copy(), [b.measured_state()], int(b._gear), 0.0
        obs, r, term, trunc, info = env.step(a)
        states.append(b.measured_state())
        r_ac += float(r)
        episode_end = bool(term or trunc)
        if episode_end or b._steps % K == 0:
            for c, v in zip(rows, (o_dec, a_dec, r_ac, mask_obs(obs), float(term), float(episode_end),
                                    trace(states, a_dec, gear), float(t))):
                rows[c].append(v)
            t += 1
        if episode_end:
            break
    ok = bool(info["success"] and not info["collided"]) and not stopped
    tr = {c: pol.extra[c] for c in ("tr_score", "tr_crash") if c in getattr(pol, "extra", {})}
    return rows, (int(ok), int(bool(info["collided"])), stopped, t), tr


def worker(k: int, config: str, model: str, decisions: int, seed: int, out: str) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from latent import make_policy

    from headland_rl.config import build_env, load_config

    env = build_env(load_config(config), seed=int(np.random.default_rng([seed, 34, k]).integers(2 ** 31)))
    b = env.unwrapped
    b.set_curriculum(1.0, 1.0)  # real tolerances, speed and gear change
    b._frontier_p = 1.0  # always from the real start of the scenario
    pol = make_policy(env, model)
    K = pol.agent.cfg.action_repeat
    data = {c: [] for c in ("o", "a", "r", "o2", "done", "cut", "m", "step")}
    eps, traces, n = [], [], 0
    while n < decisions:
        rows, e, tr = run_episode(env, pol, K)
        for c in data:
            data[c].extend(rows[c])
        eps.append(e)
        if tr:
            traces.append({"ok": e[0], "collides": e[1], "stopped": e[2], "n_dec": e[3], **tr})
        n += e[3]
    if traces:
        with open(Path(out) / f"trazas_{k:02d}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in traces)
    np.savez_compressed(Path(out) / f"reg_{k:02d}.npz", eps=np.asarray(eps, dtype=np.float64),
                        **{c: np.asarray(v, dtype=np.float32) for c, v in data.items()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="configuration with the physics in which to drive")
    ap.add_argument("--model", required=True, help="the deployed model, as in the exams (latent.py)")
    ap.add_argument("--minutes", type=float, required=True, help="total minutes of driving")
    ap.add_argument("--processes", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import multiprocessing as mp

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for f in [*out.glob("reg_*.npz"), *out.glob("trazas_*.jsonl")]:
        f.unlink()
    per = int(math.ceil(args.minutes * 60.0 / DT_DEC / args.processes))
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=worker, args=(k, args.config, args.model, per, args.seed, str(out)))
             for k in range(args.processes)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit(f"processes failed: {[p.exitcode for p in procs]}")
    e = np.concatenate([np.load(f)["eps"] for f in sorted(out.glob("reg_*.npz"))])
    print(f"{args.out}: {len(e)} episodes, {e[:, 3].sum() * DT_DEC / 60:.1f} minutes; completes {100 * e[:, 0].mean():.1f} %, "
          f"crashes {100 * e[:, 1].mean():.1f} %, stops {100 * (e[:, 2] > 0).mean():.1f} %")


if __name__ == "__main__":
    main()
