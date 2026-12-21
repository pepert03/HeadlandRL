"""The latent world model as an exam policy (scripts/evaluate_regimes.py --model latent:...).

  latent:runs/latent21/seed_0/model.pt            plans in the latent space (lat_plan)
  latent:runs/latent21/seed_0/model.pt:plan=0     its policy alone, without planning (lat_pi)
Options: samples=N, iters=N, horizon=N (planner settings; by default, those used in training).
  mu=real|filt|centre (experiment 24): where the 4 vehicle parameters given to the model come from.
    real    those of the simulator (default, the usual behaviour)
    filt  estimated while driving by the particle filter of the eighth round (experiments/10_rollout/
            identifier.py); `sens=x` is the sensor noise the filter assumes, `particles=n`
    centre  the centre of the training range (0.5): it knows nothing about the vehicle
  The 3 vineyard parameters are still the true ones (on the vehicle they come from the map).
  Several models separated by '+' (experiment 27): at each decision each model proposes its policy's command
    and all of them score every proposal by imagining in their own latent space (Agent.imagined_value); the
    best one is issued. `im=N` imagined decisions (0 = only the learned value); `pick=mean|min` how the models'
    scores are combined (min = that of the most pessimistic model). No hand-written simulator.
    `veto=u`: if at the first decision the score (mean over the models) of the chosen command is below u, the
    manoeuvre is not attempted. `abort=u`: if it later drops below u, it brakes and stays stopped.
    Experiment 33 (stop_rule.py): `persists=k` gives up only if the score has been below for k consecutive decisions;
    `collision=m` stops if at least m models imagine that the chosen command ends in a collision (`crash_k=k`
    consecutive decisions). `trace=1` stores in the exam the score and imagined collisions of each decision
    (tr_score, tr_min, tr_crash), to test other rules without driving again.
  Models with memory (experiment 29, trained with --mem): they do not receive the 4 vehicle parameters; they see
    what the vehicle did over its last decisions. No option is needed: it is part of the model itself.
  Models with a map (experiment 30, trained with --map): they do not receive the 3 vineyard numbers; they see a
    local occupancy map around the vehicle (headland_rl/envs/local_map.py). No option is needed either.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from stop_rule import StopRule
from tdmpc import TRACE_DIM, Agent, fill_slots, trace


class LatentPolicy:
    def __init__(self, env, path: str, plan: bool = True, **opc):
        self.base = env.unwrapped
        self.agents = [Agent.load(r) for r in path.split("+")]
        self.agent = self.agents[0]
        self.im, self.pick = int(opc.get("im", 3)), str(opc.get("pick", "mean")).replace("media", "mean")  # "media": older specs
        assert self.pick in ("mean", "min"), self.pick
        self.rule = StopRule(veto=float(opc["veto"]) if "veto" in opc else None,
                           abort=float(opc["abort"]) if "abort" in opc else None,
                           persists=int(opc.get("persists", 1)), collision=int(opc.get("collision", 0)),
                           crash_k=int(opc.get("crash_k", 1)))
        self.trace = str(opc.get("trace", "0")) == "1"
        c = self.agent.cfg
        c.n_samples = int(opc.get("samples", c.n_samples))
        c.iters = int(opc.get("iters", c.iters))
        c.horizon = int(opc.get("horizon", c.horizon))
        self.plan = plan
        self.mu = str(opc.get("mu", "real"))
        assert self.mu in ("real", "filt", "centre"), self.mu
        self.mem = self.agent.cfg.mem
        assert all(ag.cfg.mem == self.mem for ag in self.agents), "all models must have the same memory"
        assert not (self.mem and self.mu == "filt"), "a model with memory does not use the filter"
        self._hist, self._states, self._gear = None, [], 1
        self.local_map = self.agent.cfg.local_map
        assert all(ag.cfg.local_map == self.local_map for ag in self.agents), "all models must have the same map"
        self._g = None
        self.pf, self.prev_step = None, None
        if self.mu == "filt":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_rollout"))
            from identifier import VehicleFilter

            from headland_rl.envs.held_out import NOMINAL_SENSOR

            b, sens = self.base, float(opc.get("sens", 0))
            self.pf = VehicleFilter(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges,
                                     n=int(opc.get("particles", 512)),
                                     noise=NOMINAL_SENSOR.scaled(sens).as_tuple_si() if sens else None)
        self.extra: dict = {}
        self._t = 0.0
        self._n = 0
        self._a = None

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        t0 = b._steps == 0
        if self.pf is not None:
            if t0:
                self.pf.rng = np.random.default_rng(1235)
                self.pf.reset()
                self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max
                self._errs = []
            elif self.prev_step is not None:
                self.pf.observe(*self.prev_step, b.measured_state())  # every simulator step, as in the eighth round
        if self.mem:
            if t0:
                self._hist, self._states = np.zeros((self.mem, TRACE_DIM), dtype=np.float32), []
                self._err_aux = []
            self._states.append(b.measured_state())
        if not t0 and b._steps % self.agent.cfg.action_repeat:
            if self.pf is not None:
                self.prev_step = (b.measured_state(), int(b._gear), np.asarray(self._a, float))
            return self._a  # second batch: the command is held for `action_repeat` simulator steps
        if t0:
            # same seed in every scenario: the exam does not depend on the order or the process
            torch.manual_seed(1234)
            self._t, self._n = 0.0, 0
        start = time.perf_counter()
        if self.mem:
            if not t0:  # the previous decision has been seen in full: it goes into the memory
                self._hist = np.roll(self._hist, -1, axis=0)
                self._hist[-1] = trace(self._states, self._a, self._gear)
            self._states, self._gear = [b.measured_state()], int(b._gear)
        if self.local_map:  # what surrounds the vehicle, where it really is (as in training)
            from headland_rl.envs.local_map import occupancy_map

            self._g = occupancy_map(*b._state[:3], b.params.crop, n=self.local_map)
        if self.mu != "real":
            obs = np.array(obs, dtype=np.float32)
            if self.mu == "centre":
                obs[15:19] = 0.5
            else:
                if not t0:
                    self.pf.rejuvenate()
                m = self.pf.vehicle_mean()
                obs[15:19] = np.clip(m, 0.0, 1.0)
                self._errs.append(self._error(m))
        if self.agent.cfg.segments or self.agent.cfg.incl:
            if t0:
                self._rng_h = np.random.default_rng(1236)
            obs = fill_slots(obs, b, self.agent.cfg.segments, self.agent.cfg.incl, self._rng_h)
        if len(self.agents) > 1:
            a = self._ensemble(obs, t0)
        else:
            a = (self.agent.plan(obs, t0, explore=False, hist=self._hist, local_map=self._g) if self.plan
                 else self.agent.policy(obs, hist=self._hist, local_map=self._g))
        self._t += time.perf_counter() - start
        self._n += 1
        self._a = a
        self.extra = {"ms_decision": 1000.0 * self._t / self._n}
        if self.mem:
            # error of the first model's auxiliary output when reading the vehicle from the memory, in range units
            # (0-1), to compare with filter_err. Only meaningful for models trained with --aux
            real = np.asarray(obs, dtype=np.float32)[15:19]  # with mu=real, the observation carries the true vehicle
            self._err_aux.append(float(np.abs(self.agent.estimated_vehicle(self._hist) - real).mean()))
            self.extra.update(err_mem=self._err_aux[-1], err_mem_mean=float(np.mean(self._err_aux)))
        if len(self.agents) > 1:
            n, d = np.array(self._scores), np.array(self._chosen)
            # score of the chosen command (first decision, minimum and last), how much the models disagree on
            # it, how often the chosen model changes and what share of the decisions each one takes
            self.extra.update(v0=float(n[0, 0]), v_min=float(n[:, 0].min()), v_end=float(n[-1, 0]),
                              v0_min=float(n[0, 1]), disc0=float(n[0, 2]), disc_mean=float(n[:, 2].mean()),
                              frac_change=float(np.mean(d[1:] != d[:-1])) if len(d) > 1 else 0.0,
                              vetoed=int(self._stopped == 1), aborted=int(self._stopped == 2),
                              **{f"use_{j}": float(np.mean(d == j)) for j in range(len(self.agents))})
            if self.trace:  # one row per decision, until it stops (experiment 33)
                self.extra.update(n_dec=len(n), tr_score=";".join(f"{x:.2f}" for x in n[:, 0]),
                                  tr_min=";".join(f"{x:.2f}" for x in n[:, 1]),
                                  tr_crash="".join(str(c) for c in self._collisions))
        if self.pf is not None:
            self.prev_step = (b.measured_state(), int(b._gear), np.asarray(a, float))
            # mean absolute error of the 4 parameters, in training-range units (0-1): that of the last decision
            # and the episode mean. As in the eighth round, the wheelbase is compared with the effective one
            self.extra["filter_err"] = float(self._errs[-1].mean())
            self.extra["err_filtro_medio"] = float(np.mean(self._errs))
            for k, e in zip(("L", "delta_max", "tau_v", "tau_delta"), self._errs[-1]):
                self.extra[f"err_{k}"] = float(e)
        return a

    @torch.no_grad()
    def _ensemble(self, obs: np.ndarray, t0: bool) -> np.ndarray:
        """The command chosen jointly by all the models (see the module header)."""
        if t0:
            self._scores, self._chosen, self._collisions, self._stopped = [], [], [], 0
            self.rule.reset()
        if self._stopped:  # it has already decided not to continue: zero speed and the steering where it is
            return self._still()
        o = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
        h = None if not self.mem else torch.as_tensor(self._hist).view(1, self.mem, TRACE_DIM)
        g = None if not self.local_map else torch.as_tensor(self._g).view(1, self.local_map, self.local_map)
        zs = [ag.encode(o, h, local_map=g) for ag in self.agents]
        candidates = torch.cat([ag.act_pi(z, False)[0] for ag, z in zip(self.agents, zs)])  # (n, 2)
        n = len(candidates)
        V = torch.stack([ag.imagined_value(z.repeat(n, 1), candidates, self.im)
                         for ag, z in zip(self.agents, zs)]).nan_to_num(-1e3)  # (model, proposal)
        score = V.min(0).values if self.pick == "min" else V.mean(0)
        j = int(torch.argmax(score))
        self._scores.append((float(V[:, j].mean()), float(V[:, j].min()), float(V[:, j].std())))
        self._chosen.append(j)
        n_ch = 0
        if self.trace or self.rule.collision:  # how many models imagine that the chosen command ends in a collision
            for ag, z in zip(self.agents, zs):
                step, r_end = ag.imagined_termination(z, candidates[j:j + 1], self.im)
                n_ch += int(step[0] >= 0 and r_end[0] < 0)
        self._collisions.append(n_ch)
        self._stopped = self.rule.decide(t0, self._scores[-1][0], n_ch)
        if self._stopped:
            return self._still()
        return candidates[j].numpy()

    def _still(self) -> np.ndarray:
        from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG

        d = float(self.base.measured_state()[4]) / np.radians(DEFAULT_DELTA_ABS_DEG)
        return np.array([0.0, np.clip(d, -1.0, 1.0)], dtype=np.float32)

    def _error(self, m: np.ndarray) -> np.ndarray:
        v, un, pf = self.base.params.vehicle, self.base.unmodeled, self.pf
        real = (np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
        return np.abs(m - real)


def make_policy(env, spec: str) -> LatentPolicy:
    parts = spec.split(":")
    opc = dict(p.split("=", 1) for p in parts[1:])
    plan = opc.pop("plan", "1") != "0"
    return LatentPolicy(env, parts[0], plan, **opc)
