"""Distilled policy of the planner (experiment 12): a single network, imagining nothing.

At each step: the particle filter identifies the vehicle from what it has seen (as in experiment 10) and the
network decides with [base observation, map geometry, identified vehicle]. There is no policy pool and no
simulations: the only thing computed besides the network is the filter.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0.5 \
      --model "distilled:runs/distilled/piloto/iter_2/best_model.zip" --outdir runs/distilled/piloto/iter_2/nivel_0.5

spec = '<network .zip>[:mu=filter|student|real][:student=<F_pert student .pt>][:sens=x][:every=n][:particles=n]'
  mu=filter  vehicle identified by the filter (default; it is what the network was trained with)
  mu=student  vehicle estimated by the F_pert student (cheaper, less accurate)
  mu=real    true vehicle (oracle, to measure what identification costs)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "10_rollout"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from headland_rl.adaptation import BASE_DIM, PRIV_DIM  # noqa: E402


class DistilledPolicy:
    def __init__(self, env, policy_path: str, mu: str = "filt", student: str | None = None, sens: float = 0.0,
                 every: int = 5, particles: int = 512):
        from stable_baselines3 import PPO

        assert mu in ("filt", "student", "real")
        self.env, self.base = env, env.unwrapped
        self.mem = None
        if policy_path.endswith(".pt"):  # network with memory: also uses the history carried by the observation
            import memory

            self.mem = memory.load(policy_path)
            self._hist = lambda o: memory.history_from_obs(o, self.mem.hist)
        else:
            self.net = PPO.load(policy_path, device="cpu")
        self.mu, self.every = mu, int(every)
        self.pf = self.f = None
        if mu == "filt":
            from identifier import VehicleFilter

            from headland_rl.envs.held_out import NOMINAL_SENSOR

            b = self.base
            self.pf = VehicleFilter(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=particles,
                                     noise=NOMINAL_SENSOR.scaled(float(sens)).as_tuple_si() if sens else None)
        elif mu == "student":
            from headland_rl.adaptation import load_student

            self.f = load_student(student or "runs/F_pert/seed_0/student_best.pt", True)
        self.extra: dict = {}

    def _reset(self) -> None:
        b = self.base
        self.prev_step = None
        self.t_s, self.n = 0.0, 0
        if self.pf is not None:  # same seed as the experiment 10 planner
            seed = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
            self.pf.rng = np.random.default_rng(seed + 1)
            self.pf.reset()
            self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        t0 = time.perf_counter()
        obs = np.asarray(obs, np.float32)
        mu = obs[BASE_DIM:BASE_DIM + PRIV_DIM].copy()  # map geometry (and, with mu=real, the true vehicle)
        if self.pf is not None:
            if self.prev_step is not None:
                self.pf.observe(*self.prev_step, b.measured_state())
            if b._steps % self.every == 0:
                self.pf.rejuvenate()
            mu[3:7] = self.pf.vehicle_mean()
        elif self.f is not None:
            mu = self.f.estimate(obs[None])[0].astype(np.float32)
        x = np.concatenate([obs[:BASE_DIM], mu])
        if self.mem is not None:
            a = self.mem.act(x, self._hist(obs))
        else:
            a = self.net.predict(x[None], deterministic=True)[0][0]
        if self.pf is not None:
            self.prev_step = (b.measured_state(), int(b._gear), np.clip(np.asarray(a, np.float64), -1.0, 1.0))
        self.t_s += time.perf_counter() - t0
        self.n += 1
        self.extra = {"ms_step": 1000 * self.t_s / self.n}
        return a


def make_policy(env, spec: str) -> DistilledPolicy:
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return DistilledPolicy(env, parts[0], mu=kw.get("mu", "filt"), student=kw.get("student"),
                           sens=float(kw.get("sens", 0)), every=int(kw.get("every", 5)),
                           particles=int(kw.get("particles", 512)))
