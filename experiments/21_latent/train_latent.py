"""Trains the latent world model (tdmpc.py) in MuJoCo: one learner and several drivers in parallel.

  uv run python experiments/21_latent/train_latent.py --seed 0 --hours 5.3 --cores 32
  -> runs/latent21/seed_0/{model.pt, checkpoint.pt, weights.pt, progress.csv, data/*.npz}

The drivers (processes) collect episodes with the latest weights and leave them in `data/`; the learner reads
them, learns and publishes new weights every minute. Everything goes through files: it can be stopped and resumed
(`checkpoint.pt`).

Driver types:
  plan   plans in the latent space with noise; half of the episodes start midway along the guide path
  demo   an E_pert policy (random seed per episode) with command noise; after 150,000 steps it switches to 'plan'
  eval   plans without noise from the real exit: the learning curve

Experiment 32 (training without the Hybrid A* guide path): `--starts meta` replaces the starts midway along the
guide path with poses reached by driving at random from the goal (`start_from_goal`), and `--demo 0` removes the
demonstrations. The reward without a guide path is set in the configuration (`configs/train_lat_mj_c6e.yaml`).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

FIELDS = ("o", "a", "r", "o2", "done", "cut")
# experiment 29: memory row of each decision (tdmpc.trace) and how many decisions the episode had taken
FIELDS_MEM = ("m", "step")
# experiment 30: local occupancy map (headland_rl/envs/local_map.py) before and after each decision, from 0 to 255
FIELDS_MAP = ("g", "g2")


class RepeatAction:
    """Holds each command for k simulator steps (second batch): one decision = k steps, summed reward.
    With `pf` (experiment 25), the particle filter observes every simulator step, as in the exam."""

    def __init__(self, env, k: int, pf=None):
        self.env, self.k, self.unwrapped, self.pf = env, int(k), env.unwrapped, pf
        self.states, self.gear = [], 1  # what was measured in the last decision, for the memory (experiment 29)

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, a):
        total = 0.0
        b = self.unwrapped
        measures = b is not None and hasattr(b, "measured_state")
        self.states, self.gear = ([b.measured_state()], int(b._gear)) if measures else ([], 1)
        for _ in range(self.k):
            if self.pf is not None:
                s0, g0 = b.measured_state(), int(b._gear)
            obs, r, term, trunc, info = self.env.step(a)
            if measures:
                self.states.append(b.measured_state())
            if self.pf is not None:
                self.pf.observe(s0, g0, np.asarray(a, float), b.measured_state())
            total += r
            if term or trunc:
                break
        return obs, total, term, trunc, info


def start_from_goal(env, rng, max_segments_: int = 5, max_dec: int = 24, k: int = 5, far: float = 0.5):
    """Experiment 32: a mid-manoeuvre start without a guide path. Places the vehicle at the goal of a library
    scenario and drives it at random, in the same simulator as training, for 1 to `max_segments_` segments; the pose
    where it ends up is the start.
    - Each segment lasts from 6 to `max_dec` decisions of `k` steps, in a random direction and at a random speed.
    - The steering is drawn and held; it changes in 1 out of every 5 decisions.
    - If a decision ends in a collision, it is undone (the vehicle returns, stopped, to where it was before it) and
      another steering is drawn; after 3 consecutive collisions the segment ends.
    - The first segment is in reverse: the goal is reached driving forwards, so what precedes arriving is exactly that.
    It uses neither a planner nor vehicle equations: where one can get from the goal one can, in principle, return.
    Returns (scenario, pose) or None if it has not moved `far` metres away from the goal.
    env.reset(options={"scenario": scenario, "start": pose}) must be called afterwards."""
    from headland_rl.envs.geometry import goal_pose, pose_errors

    base = env.unwrapped
    inside = env.env if isinstance(env, RepeatAction) else env  # without grouping steps: here reaching the goal does not cut anything
    i = int(base._lib_pool[rng.integers(len(base._lib_pool))])
    meta = goal_pose(base._library.get(i)[0])
    inside.reset(options={"scenario": i, "start": meta})
    pose = meta
    for segment in range(int(rng.integers(1, max_segments_ + 1))):
        v = float(rng.uniform(0.5, 1.0)) * (-1.0 if segment == 0 or rng.random() < 0.5 else 1.0)
        turn, failures = float(rng.uniform(-1, 1)), 0
        for _ in range(int(rng.integers(6, max_dec + 1))):
            if rng.random() < 0.2:
                turn = float(rng.uniform(-1, 1))
            a = np.array([v, turn], dtype=np.float32)
            collision = trunc = False
            for _ in range(k):
                *_, trunc, info = inside.step(a)
                collision = bool(info["collided"])
                if collision or trunc:
                    break
            if collision or trunc:
                inside.reset(options={"scenario": i, "start": pose})
                turn, failures = float(rng.uniform(-1, 1)), failures + 1
                if failures == 3:
                    break
            else:
                pose, failures = base._state[:3].copy(), 0
    if pose_errors(pose, meta)[0] < far:
        return None
    return i, pose


def _save(path: Path, **data) -> None:
    tmp = path.with_suffix(".tmp")  # no .npz: the learner only reads finished files
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)


# ---------------------------------------------------------------------- drivers
def driver(k: int, kind: str, folder: str, config: str, seed: int, demos: list[str], step_file: int,
              demo_steps: int = 150_000, action_repeat: int = 1, mu: str = "real", local_map: int = 0,
              starts: str = "guide", segments: bool = False, incl: bool = False) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.local_map import occupancy_map
    from tdmpc import TRACE_DIM, Agent, fill_slots, trace

    folder = Path(folder)
    rng = np.random.default_rng([seed, 7, k])
    torch.manual_seed(int(rng.integers(2 ** 31)))
    env = build_env(load_config(config), seed=int(rng.integers(2 ** 31)))
    base = env.unwrapped
    pf = None
    if mu == "filt":
        # experiment 25: the model receives (and stores in the data) the vehicle estimated by the eighth-round
        # filter, with its usual settings, instead of the true one. The demonstration policies still see the true one
        sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
        from identifier import VehicleFilter

        pf = VehicleFilter(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=512,
                            seed=int(rng.integers(2 ** 31)))

    def estimated(o: np.ndarray) -> np.ndarray:
        if mu == "centre":  # experiment 29, blind variant: never sees the vehicle
            o = np.array(o, dtype=np.float32)
            o[15:19] = 0.5
            return o
        if segments or incl:  # experiment 39, part E
            return fill_slots(o, base, segments, incl, rng)
        if pf is None:
            return o
        o = np.array(o, dtype=np.float32)
        o[15:19] = np.clip(pf.vehicle_mean(), 0.0, 1.0)
        return o

    def view() -> np.ndarray:
        # what surrounds the vehicle, where it really is (a sensor that sees the rows does not depend on the
        # position the vehicle believes it has)
        return occupancy_map(*base._state[:3], base.params.crop, n=local_map)

    fields = FIELDS + FIELDS_MEM + (FIELDS_MAP if local_map else ())
    env = RepeatAction(env, action_repeat, pf)
    if kind != "eval":
        # half of the episodes from the real exit and half from a random point of the guide path, with the real
        # tolerances, speed and gear change. With starts="meta" (experiment 32) the guide path is not used: that
        # half comes from `start_from_goal`
        base.set_curriculum(1.0, 1.0)
        base._frontier_p = 0.5 if starts == "guide" else 1.0
    policies = {}
    agent, version, seen = None, -1, 0.0
    weights = folder / "weights.pt"
    batch = {c: [] for c in fields}
    eps, n_fich, n_batch, n_total = [], 0, 0, 0
    while not (folder / "DONE").exists():
        if kind == "demo" and n_total >= demo_steps:
            # the demonstrations are a seed (they are much faster to collect than planning and, without a cap,
            # would fill the memory): once the quota is met, this driver switches to planning like the others
            kind, policies = "plan", {}
        if kind != "demo" and weights.exists() and weights.stat().st_mtime > seen:
            try:
                seen = weights.stat().st_mtime
                agent = Agent.load(str(weights))
                version = int(torch.load(str(weights), map_location="cpu", weights_only=False).get("version", 0))
            except Exception as e:  # the learner was replacing it: retried in the next episode
                print(f"[driver {k}] weights not read: {e}", flush=True)
        if kind == "eval" and agent is None:
            time.sleep(5)
            continue
        sem = start_from_goal(env, rng, k=action_repeat) if kind != "eval" and starts == "meta" and rng.random() < 0.5 else None
        obs_real, _ = env.reset() if sem is None else env.reset(options={"scenario": sem[0], "start": sem[1]})
        if pf is not None:
            pf.reset()
            pf.v_lim, pf.vr_lim = base.params.vehicle.v_max, base.params.vehicle.v_rev_max
        obs = estimated(obs_real)
        g = view() if local_map else None
        pol, sigma = None, 0.0
        if kind == "demo":
            path = demos[int(rng.integers(len(demos)))]
            if path not in policies:
                from stable_baselines3 import PPO

                policies[path] = PPO.load(path, device="cpu")
            pol, sigma = policies[path], float(rng.choice([0.0, 0.1, 0.2, 0.4]))
        at_random, remains = np.zeros(2, dtype=np.float32), 0
        real = bool(base._at_frontier) and sem is None
        t, episode_end, ret = 0, False, 0.0
        K = agent.cfg.mem if agent is not None else 0
        hist = np.zeros((max(K, 1), TRACE_DIM), dtype=np.float32)
        while not episode_end:
            if pol is not None:
                a = pol.predict(obs_real, deterministic=True)[0] + sigma * rng.normal(size=2)
            elif agent is not None:
                a = agent.plan(obs, t == 0, explore=(kind != "eval"), hist=hist if K else None, local_map=g)
            else:
                # before the first weights: random commands held for a while (changing sign at every step leaves
                # the vehicle stopped because of the gear change)
                if remains == 0:
                    at_random, remains = rng.uniform(-1, 1, size=2).astype(np.float32), int(rng.integers(5, 25))
                a, remains = at_random, remains - 1
            a = np.clip(np.asarray(a, dtype=np.float32), -1, 1)
            obs_real, r, term, trunc, info = env.step(a)
            if pf is not None:
                pf.rejuvenate()
            obs2 = estimated(obs_real)
            row = trace(env.states, a, env.gear)
            hist = np.roll(hist, -1, axis=0)
            hist[-1] = row
            g2 = view() if local_map else None
            for c, v in zip(fields, (obs, a, r, obs2, float(term), 1.0, row, float(t), g, g2)):
                batch[c].append(v)
            batch["cut"][-1] = float(term or trunc)
            obs, g, episode_end, t, ret = obs2, g2, term or trunc, t + 1, ret + r
        eps.append((int(info["success"] and not info["collided"]), int(info["collided"]), int(real), t, ret, version))
        n_batch += t
        n_total += t
        if n_batch >= step_file:
            _save(folder / "data" / f"c{k:02d}_{kind}_{int(time.time())}_{n_fich:05d}.npz",
                     **{c: np.asarray(v, dtype=np.uint8 if c in FIELDS_MAP else np.float32)
                        for c, v in batch.items()},
                     eps=np.asarray(eps, dtype=np.float64))
            batch = {c: [] for c in fields}
            eps, n_fich, n_batch = [], n_fich + 1, 0


# ---------------------------------------------------------------------- memory
class ReplayBuffer:
    """Ring buffer of transitions. Sequences do not cross episode ends: `val` cuts them."""

    def __init__(self, cap: int, obs_dim: int, mem: int = 0, local_map: int = 0):
        from tdmpc import TRACE_DIM

        self.cap, self.n, self.i, self.mem, self.local_map = cap, 0, 0, mem, local_map
        if mem:
            self.m = np.zeros((cap, TRACE_DIM), np.float32)
            self.step = np.zeros(cap, np.float32)
        if local_map:  # 1 byte per cell: with 32 x 32 cells, 2 kB per transition
            self.g = np.zeros((cap, local_map, local_map), np.uint8)
            self.g2 = np.zeros((cap, local_map, local_map), np.uint8)
        self.o = np.zeros((cap, obs_dim), np.float32)
        self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, 2), np.float32)
        self.r = np.zeros(cap, np.float32)
        self.done = np.zeros(cap, np.float32)
        self.cut = np.ones(cap, np.float32)

    def add(self, d) -> None:
        m = len(d["r"])
        idx = (self.i + np.arange(m)) % self.cap
        for c in FIELDS + (FIELDS_MEM if self.mem else ()) + (FIELDS_MAP if self.local_map else ()):
            getattr(self, c)[idx] = d[c]
        self.i, self.n = int((self.i + m) % self.cap), min(self.n + m, self.cap)

    def _window(self, idx0, H: int):
        """Memory of the sequences starting at transitions `idx0` (B,): the `mem` rows before the starting
        observation (zero for those before the start of the episode) and the H rows of the sequence itself."""
        rel = np.arange(-self.mem, H)  # (mem + H,): oldest first
        v = self.m[(idx0[:, None] + rel) % self.cap]
        v[-rel[None, :] > self.step[idx0][:, None]] = 0.0
        return v

    def sample(self, B: int, H: int, rng, disp: str = "cpu"):
        import torch

        i0 = rng.integers(self.n, size=B)
        idx = (i0[None, :] + np.arange(H)[:, None]) % self.cap  # (H, B)
        cut = self.cut[idx]
        val = np.ones_like(cut)
        val[1:] = np.cumprod(1.0 - cut[:-1], axis=0)
        t = lambda x: torch.from_numpy(x).to(disp, non_blocking=True)  # noqa: E731
        base = (t(self.o[idx]), t(self.a[idx]), t(self.r[idx]), t(self.o2[idx]), t(self.done[idx]), t(val))
        if not (self.mem or self.local_map):
            return base
        h = t(self._window(idx[0], H)) if self.mem else None
        if not self.local_map:
            return base + (h,)
        return base + (h, t(self.g[idx[0]]), t(self.g2[idx]))


# ---------------------------------------------------------------------- learner
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/train_lat_mj.yaml")
    ap.add_argument("--root", default="runs/latent21")
    ap.add_argument("--hours", type=float, default=5.3)
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--threads", type=int, default=8, help="learner threads; the remaining cores are drivers")
    ap.add_argument("--demo", type=int, default=3, help="drivers that start by giving demonstrations")
    ap.add_argument("--capacity", type=int, default=3_000_000)
    ap.add_argument("--seed-steps", type=int, default=20_000, help="steps in memory before learning starts")
    ap.add_argument("--steps-per-file", type=int, default=2000)
    ap.add_argument("--round", dest="round_", type=int, default=1, choices=[1, 2], help="2 = second training round of the README")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="where the learner runs; the drivers always run on CPU")
    ap.add_argument("--width", type=int, default=128, help="size of the latent and the layers (TD-MPC2: 512)")
    ap.add_argument("--max-updates", type=int, default=0, help="stop after this many updates (tests)")
    ap.add_argument("--mu", default="real", choices=["real", "filt", "centre"],
                    help="filt = the model receives the vehicle estimated by the particle filter (exp. 25); "
                         "centre = it receives nothing about the vehicle (exp. 29, blind variant)")
    ap.add_argument("--mem", type=int, default=0,
                    help="experiment 29: previous decisions seen by the encoder instead of the 4 vehicle "
                         "parameters (0 = no memory)")
    ap.add_argument("--aux", type=float, default=0.0,
                    help="with --mem: weight of the auxiliary output that predicts the true vehicle from the memory")
    ap.add_argument("--map", type=int, default=0,
                    help="experiment 30: side, in cells, of the local occupancy map seen by the encoder instead "
                         "of the 3 vineyard numbers (0 = no map; 32 = 16 m x 16 m with 0.5 m cells)")
    ap.add_argument("--demos", default="runs/E_pert/seed_*/best_model.zip",
                    help="policies that give the initial demonstrations (comma-separated patterns)")
    ap.add_argument("--segments", action="store_true", help="the model knows how many segments it has driven (exp. 39)")
    ap.add_argument("--incl", action="store_true", help="the model measures the terrain inclination (exp. 39)")
    ap.add_argument("--starts", default="guide", choices=["guide", "meta"],
                    help="where the half of the episodes not starting at the real exit start from: guide = a point "
                         "of the Hybrid A* guide path; meta = driving at random from the goal (experiment 32)")
    args = ap.parse_args()
    t_ini = time.time()

    import multiprocessing as mp

    import torch

    from tdmpc import Agent, Cfg

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, 21])
    out = Path(args.root) / f"seed_{args.seed}"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "DONE").unlink(missing_ok=True)

    disp = args.device
    if disp == "auto":
        disp = "cuda" if torch.cuda.is_available() else "cpu"
    if disp == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda, but this torch does not see any GPU")
    if args.mem and args.mu != "real":
        raise SystemExit("--mem requires --mu real: the memory replaces the filter")
    size_kw = dict(latent=args.width, hidden=args.width, mem=args.mem, w_aux=args.aux if args.mem else 0.0,
               local_map=args.map, segments=args.segments, incl=args.incl)
    cfg = Cfg(**size_kw) if args.round_ == 1 else Cfg(action_repeat=5, gamma=0.995 ** 5, residual=True, w_end=5.0, **size_kw)
    demo_steps = 150_000 if args.round_ == 1 else 60_000
    agent = Agent(cfg).to(disp)
    agent.prepare()
    n_act, steps, hours_prev, seen_items = 0, 0, 0.0, set()
    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists():  # resume
        d = torch.load(checkpoint, map_location="cpu", weights_only=False)
        agent.load_state_dict(d["model"])
        agent.opt.load_state_dict(d["opt"])
        agent.opt_pi.load_state_dict(d["opt_pi"])
        agent.scale.v = d["scale"]
        n_act, steps, hours_prev = d["n_act"], d["steps"], d["hours"]
        print(f"[learner] resuming: {n_act} updates, {steps} steps, {hours_prev:.2f} h", flush=True)
    mem = ReplayBuffer(args.capacity, agent.cfg.obs_dim, agent.cfg.mem, agent.cfg.local_map)
    # on resuming, the memory is rebuilt from the most recent files (without counting them again)
    old_items = sorted(glob.glob(str(out / "data" / "*.npz")), key=os.path.getmtime)
    full = 0
    for f in reversed(old_items):
        if full >= args.capacity:
            seen_items.add(f)
            continue
        full += len(np.load(f)["r"])
    for f in old_items:
        if f not in seen_items:
            mem.add(np.load(f))
            seen_items.add(f)

    def publish() -> None:
        tmp = out / "weights.tmp"
        torch.save({**agent.weights(), "version": n_act}, tmp)
        os.replace(tmp, out / "weights.pt")

    if n_act > 0:
        publish()
    demos = sorted(f for pattern in args.demos.split(",") for f in glob.glob(str(ROOT / pattern)))
    n_cond = max(args.cores - args.threads, 2)
    n_demo = min(args.demo, n_cond - 2) if demos else 0
    kinds = ["eval"] + ["demo"] * n_demo + ["plan"] * (n_cond - 1 - n_demo)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=driver, args=(k, t, str(out), args.config, args.seed * 1000 + int(time.time()) % 997,
                                                 demos, args.steps_per_file, demo_steps, cfg.action_repeat, args.mu, cfg.local_map,
                                                 args.starts, args.segments, args.incl),
                         daemon=True)
             for k, t in enumerate(kinds)]
    for p in procs:
        p.start()
    print(f"[learner] {len(procs)} drivers ({kinds.count('plan')} plan, {n_demo} demo, 1 eval), "
          f"{args.threads} threads, learner on {disp}, width {args.width}, starts {args.starts}", flush=True)

    fresh = not (out / "progress.csv").exists()
    fcsv = open(out / "progress.csv", "a", newline="")
    wcsv = csv.writer(fcsv)
    if fresh:
        wcsv.writerow(["hours", "actualizaciones", "steps", "tipo", "episodes", "success", "collision", "exito_real",
                       "n_real", "retorno", "loss", "cons", "rew", "val", "term", "q", "scale"])
    acum = {t: [] for t in ("plan", "demo", "eval")}
    perd: list[dict] = []
    t_pub = t_log = t_checkpoint = time.time()

    def read() -> None:
        nonlocal steps
        # only the timestamps of new files are checked (measured: timestamping 3,000 files on the network disk costs
        # 0.5 s the first time and 0.01 s afterwards, so it was not a brake; kept for tidiness)
        new_items = [f for f in glob.glob(str(out / "data" / "*.npz")) if f not in seen_items]
        for f in sorted(new_items, key=os.path.getmtime):
            seen_items.add(f)
            try:
                d = np.load(f)
                mem.add(d)
                steps += len(d["r"])
                acum[Path(f).name.split("_")[1]].extend(d["eps"].tolist())
            except Exception as e:
                print(f"[learner] {f}: {e}", flush=True)

    def hours() -> float:
        return hours_prev + (time.time() - t_ini) / 3600.0

    def save_checkpoint() -> None:
        tmp = out / "checkpoint.tmp"
        torch.save({"model": agent.state_dict(), "opt": agent.opt.state_dict(),
                    "opt_pi": agent.opt_pi.state_dict(), "scale": agent.scale.v, "n_act": n_act, "steps": steps,
                    "hours": hours()}, tmp)
        os.replace(tmp, checkpoint)

    c = agent.cfg
    t_read = 0.0
    while (time.time() - t_ini) / 3600.0 < args.hours and not (args.max_updates and n_act >= args.max_updates):
        if time.time() - t_read > 3.0:
            read()
            t_read = time.time()
        if mem.n < args.seed_steps:
            time.sleep(2)
            read()
            continue
        perd.append(agent.update(*mem.sample(c.batch, c.horizon, rng, disp)))
        n_act += 1
        now = time.time()
        # the first weights are published straight away: the drivers stop issuing random commands
        if now - t_pub > 60 or not (out / "weights.pt").exists():
            publish()
            t_pub = now
        if now - t_checkpoint > 900:
            save_checkpoint()
            t_checkpoint = now
        if now - t_log > 600:
            m = {k: float(np.mean([p[k] for p in perd])) for k in perd[0]} if perd else {}
            for kind, e in acum.items():
                if not e:
                    continue
                e = np.asarray(e)
                real = e[e[:, 2] == 1]
                wcsv.writerow([f"{hours():.3f}", n_act, steps, kind, len(e), f"{e[:, 0].mean():.4f}",
                               f"{e[:, 1].mean():.4f}", f"{real[:, 0].mean():.4f}" if len(real) else "", len(real),
                               f"{e[:, 4].mean():.2f}"] + [f"{m.get(k, float('nan')):.4f}" for k in
                                                           ("total", "cons", "rew", "val", "term", "q", "scale")])
            fcsv.flush()
            ev = np.asarray(acum["eval"]) if acum["eval"] else np.zeros((0, 6))
            print(f"[learner] {hours():.2f} h, {n_act} upd., {steps} steps, eval {len(ev)} ep. "
                  f"success {ev[:, 0].mean() if len(ev) else float('nan'):.3f}, loss {m.get('total', 0):.3f}",
                  flush=True)
            acum = {t: [] for t in acum}
            perd, t_log = [], now

    (out / "DONE").write_text("done")
    save_checkpoint()
    publish()
    torch.save({**agent.weights(), "version": n_act, "steps": steps, "hours": hours()}, out / "model.pt")
    print(f"[learner] done: {n_act} updates, {steps} steps, {hours():.2f} h -> {out / 'model.pt'}", flush=True)
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    main()
