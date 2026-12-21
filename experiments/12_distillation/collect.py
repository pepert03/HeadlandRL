"""Data collection for distilling the planner into a single network (experiment 12).

The experiment 10 planner (70 policies + filter + recovery) acts as the expert. At each step it stores what a
pool policy sees, [base observation (12), map geometry (3), vehicle estimated by the filter (4)], and the action
the expert would send. The driver can be:
  - the expert (iteration 0: behaviour cloning), or
  - the already trained student, with the expert "in the shadow" (DAgger): the expert keeps planning from wherever
    the vehicle is and says what it would do, but the executed action is the student's. This way the student learns
    to correct its own deviations, which would never appear with only the expert driving.

Only scenarios from the TRAINING library are used, and the 400 of the calibration set
(data/eval/selector_lib_v1.json), used to validate the student, are held out from it. The unmodelled dynamics
of each episode is drawn from the given levels.

  uv run python experiments/12_distillation/collect.py --episodes 600 --workers 12 --out runs/distilled/piloto/data/iter_0.npz
  uv run python experiments/12_distillation/collect.py --episodes 600 --workers 12 --student-net runs/distilled/piloto/iter_0/best_model.zip \
      --seed 1 --out runs/distilled/piloto/data/iter_1.npz
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

import numpy as np  # noqa: E402

POOL = "all+E_pert_arma+E_pert_extended+E_pert_smooth_ft+E_pert_smooth2_ft+E_pert_margin+E"
# the best model of experiment 10 (fifth round, `recovery_reverse`)
SPEC = f"pool={POOL}:model=filt:hypotheses=4:filt=8:mu_pol=filt:recup=1:manoeuvres=reverse23"

_W: dict = {}


def training_indices(library: str, heldout: str) -> np.ndarray:
    """Library scenarios that are not in the calibration set."""
    from headland_rl.envs.library import ScenarioLibrary

    lib = ScenarioLibrary(library)

    def cache_key(s: dict) -> tuple:
        return tuple(round(float(v), 6) for v in s["start"]) + (round(float(s["params"]["crop"]["headland_width"]), 6),
                                                                round(float(s["params"]["vehicle"]["L"]), 6))

    outside = {cache_key(s) for s in json.load(open(heldout, encoding="utf-8"))["scenarios"]}
    return np.array([i for i in range(len(lib)) if cache_key(lib._scen[i]) not in outside], dtype=int)


def _init(args) -> None:
    import torch

    torch.set_num_threads(1)
    import rollout
    from headland_rl.config import build_env, load_config

    env = build_env(load_config(args.config))
    _W["env"] = env
    _W["exp"] = rollout.make_policy(env, f"{args.student}:{args.spec}")
    _W["student"] = None
    if args.student_net and args.student_net.endswith(".pt"):  # network with memory (memory.py)
        sys.path.insert(0, str(HERE))
        import memory

        mem_net = memory.load(args.student_net)
        _W["student"] = lambda x, obs: mem_net.act(x, memory.history_from_obs(obs, mem_net.hist))
    elif args.student_net:
        from stable_baselines3 import PPO

        ppo = PPO.load(args.student_net, device="cpu")
        _W["student"] = lambda x, obs: ppo.predict(x[None], deterministic=True)[0][0]


def _episode(task: tuple) -> dict:
    """One episode: (number, library scenario, seed, unmodelled-dynamics level, whether the student drives)."""
    from headland_rl.adaptation import BASE_DIM
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    ep_idx, idx, seed, level, drive = task
    env, exp, student = _W["env"], _W["exp"], _W["student"]
    un = sample_unmodeled(np.random.default_rng(seed), level) if level > 0 else UnmodeledDynamics()
    obs, _ = env.reset(seed=seed, options={"scenario": int(idx), "unmodeled": un})
    X, Y, A, M, done, info = [], [], [], [], False, {}
    modes = {"pol": 0, "cont": 0, "stop": 1, "recc": 2}
    while not done:
        a_exp = np.clip(np.asarray(exp(obs), np.float32).reshape(-1), -1.0, 1.0)
        x = np.concatenate([np.asarray(obs, np.float32)[:BASE_DIM], exp._mu(obs)]).astype(np.float32)
        X.append(x)
        Y.append(a_exp)
        M.append(modes[exp.choice[0]])  # what the planner is doing (auxiliary objective of the network with memory)
        if drive:
            a = np.clip(np.asarray(student(x, obs), np.float32).reshape(-1), -1.0, 1.0)
            exp.executed(a)  # the imagined delay and the filter must use the action that is executed
        else:
            a = a_exp
        A.append(a)  # the executed command: with it and the observation the history the network sees is rebuilt
        obs, _, term, trunc, info = env.step(a)
        done = term or trunc
    return {"ep": ep_idx, "idx": int(idx), "level": float(level), "student": bool(drive),
            "ok": bool(info["success"] and not info["collided"]), "collision": bool(info["collided"]),
            "X": np.array(X), "Y": np.array(Y), "A": np.array(A), "mode": np.array(M, dtype=np.int8)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_F_pert.yaml")
    ap.add_argument("--student", default="runs/F_pert/seed_0/student_best.pt", help="F_pert student of the expert")
    ap.add_argument("--spec", default=SPEC, help="expert planner (experiments/10_rollout format)")
    ap.add_argument("--student-net", default=None,
                    help="distilled network that drives (.zip without memory, .pt with memory); without it the expert drives")
    ap.add_argument("--frac-expert", type=float, default=0.0,
                    help="with --student-net, fraction of episodes that the expert drives anyway")
    ap.add_argument("--library", default="data/libraries/joint_v1.npz")
    ap.add_argument("--held-out", default="data/eval/selector_lib_v1.json")
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--levels", default="0,0.5,1", help="unmodelled-dynamics levels to draw from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    pool = training_indices(args.library, args.held_out)
    levels = [float(x) for x in args.levels.split(",")]
    idx = rng.choice(pool, size=args.episodes, replace=args.episodes > len(pool))
    tasks = [(k, int(i), int(1_000_000 * (args.seed + 1) + k), float(rng.choice(levels)),
               bool(args.student_net) and rng.random() >= args.frac_expert) for k, i in enumerate(idx)]
    print(f"{len(pool)} training scenarios available; {len(tasks)} episodes, "
          f"driven by {'the student ' + args.student_net if args.student_net else 'the expert'}", flush=True)

    import multiprocessing as mp

    t0, results = time.time(), []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args,)) as pool_:
        for k, r in enumerate(pool_.imap_unordered(_episode, tasks), start=1):
            results.append(r)
            if k % 50 == 0 or k == len(tasks):
                ok = np.mean([x["ok"] for x in results])
                print(f"  {k}/{len(tasks)} episodes, success {ok:.1%}, {sum(len(x['X']) for x in results)} steps, "
                      f"{time.time() - t0:.0f} s", flush=True)
    results.sort(key=lambda r: r["ep"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lens = np.array([len(r["X"]) for r in results])
    np.savez_compressed(
        out, X=np.concatenate([r["X"] for r in results]), Y=np.concatenate([r["Y"] for r in results]), lens=lens,
        A=np.concatenate([r["A"] for r in results]), mode=np.concatenate([r["mode"] for r in results]),
        idx=np.array([r["idx"] for r in results]), level=np.array([r["level"] for r in results]),
        student=np.array([r["student"] for r in results]), ok=np.array([r["ok"] for r in results]),
        collision=np.array([r["collision"] for r in results]),
        meta=np.array(json.dumps({"spec": args.spec, "student": args.student, "student_net": args.student_net,
                                  "seed": args.seed, "levels": levels})))
    per = {str(n): float(np.mean([r["ok"] for r in results if r["level"] == n])) for n in levels}
    print(f"-> {out}: {lens.sum()} steps; success per level {per}; collisions {np.mean([r['collision'] for r in results]):.1%} "
          f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
