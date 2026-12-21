"""Classical estimator of the vehicle parameters (comparison for the step F student).

Least-squares identification with the simulator's model, over everything driven
in the episode (not only the last 32 steps the student sees):

  lags (first order, exact discretisation):
      delta[t+1] - delta[t] = a_d * (delta_cmd[t] - delta[t]),  a_d = 1 - exp(-dt / tau_delta)
      v[t+1]     - v[t]     = a_v * (v_obj[t]     - v[t]),      a_v = 1 - exp(-dt / tau_v)
    (v_obj = speed command, or 0 while changing gear)
  wheelbase (bicycle):  dtheta/dt = v * tan(delta) / L
  maximum steering: the largest |delta| reached when the command asked for more (lower bound);
    with no observed saturation, the centre of the range.

With little excitation (few useful samples) each parameter stays at the centre of
its training range, like an uninformed student. The vineyard geometry comes from
the map (like the student in map mode). Unmodelled effects (command delay,
backlash, slip...) are not in the model and bias the estimate: exactly what we
want to compare against the learned estimator.
"""
from __future__ import annotations

import math

import numpy as np

from ..envs.headland_env import DEFAULT_DELTA_ABS_DEG, V_DEADBAND
from ..envs.params import DomainRanges

BASE_DIM, PRIV_DIM = 12, 7


class LeastSquaresIdentifier:
    """Accumulates the episode's (state, command) pairs and estimates L, delta_max, tau_v, tau_delta."""

    def __init__(self, dt: float, v_max: float, v_rev_max: float, ranges: DomainRanges | None = None,
                 min_samples: int = 8, min_excitation: float = 0.02):
        self.dt, self.v_max, self.v_rev = dt, v_max, v_rev_max
        self.r = ranges or DomainRanges()
        self.min_samples, self.min_exc = min_samples, min_excitation
        self.reset()

    def reset(self) -> None:
        self.obs: list[np.ndarray] = []
        self.cmd: list[np.ndarray] = []  # physical command (v, delta) already clipped to the action space

    def add(self, obs_base: np.ndarray, action_norm: np.ndarray) -> None:
        a = np.clip(np.asarray(action_norm, dtype=np.float64), -1.0, 1.0)
        v = a[0] * (self.v_max if a[0] >= 0 else self.v_rev)
        self.obs.append(np.asarray(obs_base[:BASE_DIM], dtype=np.float64))
        self.cmd.append(np.array([v, a[1] * math.radians(DEFAULT_DELTA_ABS_DEG)]))

    @staticmethod
    def _ls_gain(dx: np.ndarray, e: np.ndarray, min_exc: float, n_min: int) -> float | None:
        m = np.abs(e) > min_exc
        if m.sum() < n_min:
            return None
        g = float(np.sum(dx[m] * e[m]) / np.sum(e[m] ** 2))
        return g if 0.0 < g < 1.0 else None

    def estimate(self) -> dict:
        """Estimated physical parameters (or the centre of the range if there is no data)."""
        r = self.r
        mid = {"L": np.mean(r.L), "delta_max_deg": np.mean(r.delta_max_deg),
               "tau_v": np.mean(r.tau_v), "tau_delta": np.mean(r.tau_delta)}
        if len(self.obs) < 3:
            return mid
        o, c = np.array(self.obs), np.array(self.cmd)
        th = np.arctan2(o[:, 3], o[:, 2])
        v, de, gear = o[:, 4], o[:, 5], o[:, 10]
        out = dict(mid)

        # maximum steering: observed saturation (the command asks for more than the wheel reaches)
        sat = (np.abs(c[:-1, 1]) > np.abs(de[1:]) + math.radians(2)) & (
            np.abs(np.diff(de)) < math.radians(0.3))
        if sat.sum() >= 3:
            out["delta_max_deg"] = float(np.degrees(np.abs(de[1:][sat]).max()))
        dmax = math.radians(out["delta_max_deg"])

        # steering lag (command clipped to the estimated maximum steering)
        e_d = np.clip(c[:-1, 1], -dmax, dmax) - de[:-1]
        a_d = self._ls_gain(np.diff(de), e_d, self.min_exc, self.min_samples)
        if a_d is not None:
            out["tau_delta"] = -self.dt / math.log(1.0 - a_d)

        # speed lag: target = command if it matches the engaged gear, otherwise 0
        want = np.where(c[:-1, 0] > V_DEADBAND, 1, np.where(c[:-1, 0] < -V_DEADBAND, -1, 0))
        v_obj = np.where((want == 0) | (want == gear[:-1]), c[:-1, 0], 0.0)
        a_v = self._ls_gain(np.diff(v), v_obj - v[:-1], self.min_exc, self.min_samples)
        if a_v is not None:
            out["tau_v"] = -self.dt / math.log(1.0 - a_v)

        # wheelbase: theta' = v tan(delta) / L, with the next step's wheel angle (the one that moves it)
        dth = np.arctan2(np.sin(np.diff(th)), np.cos(np.diff(th))) / self.dt
        u = v[1:] * np.tan(de[1:])
        m = np.abs(u) > 0.05
        if m.sum() >= self.min_samples:
            k = float(np.sum(dth[m] * u[m]) / np.sum(u[m] ** 2))  # k = 1/L
            if k > 0:
                out["L"] = 1.0 / k
        return out


class ClassicalEstimatorPolicy:
    """E (oracle) driven with the parameters estimated by LeastSquaresIdentifier.

    Uses the environment of a step F student (privileged observation, optionally
    with history): it only reads the base part and the map geometry from the
    observation; the true vehicle parameters it contains are not used.
    """

    def __init__(self, teacher_path: str, env):
        from stable_baselines3 import PPO

        self.teacher = PPO.load(teacher_path, device="cpu")
        self.env = env
        base = env.unwrapped
        veh = base.params.vehicle
        self.identifier = LeastSquaresIdentifier(base.dt, veh.v_max, veh.v_rev_max, base.ranges)
        self.n_priv = int(self.teacher.observation_space.shape[0]) - BASE_DIM
        self._last = None

    def estimate_norm(self, obs: np.ndarray) -> np.ndarray:
        """Normalised privileged vector: true geometry (map) + estimated vehicle."""
        base = self.env.unwrapped
        fitted = self.identifier.estimate()
        mu = np.array(base.params.as_privileged_vector(), dtype=np.float32)
        mu[3:7] = [fitted["L"], fitted["delta_max_deg"], fitted["tau_v"], fitted["tau_delta"]]
        out = base._normalize_privileged(mu)
        if self.n_priv > PRIV_DIM:  # oracle with unmodelled dynamics: not estimated (0 = none)
            out = np.concatenate([out, np.zeros(self.n_priv - PRIV_DIM, np.float32)])
        return out

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        base = self.env.unwrapped
        if base._steps == 0:
            self.identifier.reset()
            self._last = None
        o = np.asarray(obs, dtype=np.float32)
        if self._last is not None:  # (previous obs, previous command) completes a sample
            self.identifier.add(*self._last)
        x = np.concatenate([o[:BASE_DIM], self.estimate_norm(o)])[None]
        act = self.teacher.predict(x, deterministic=True)[0][0]
        self._last = (o[:BASE_DIM].copy(), act.copy())
        return act
