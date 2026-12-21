"""Identifying the vehicle while it drives: particle filter with the internal simulator's model.

Each particle is a possible vehicle:
  - the 4 parameters the student estimates: wheelbase L, maximum steering and speed and steering time constants;
  - 6 of the unmodelled dynamics: slope, slip, backlash, steering slower with speed, throttle dead band
    and command delay.
Understeer is not separated from the wheelbase: the turning depends only on L / (1 - understeer), so they
cannot be told apart from the motion. The filter estimates the EFFECTIVE wheelbase, the one that explains how
the vehicle turns.

At each step, each particle predicts the next state from the observed one and the command sent, with the
same equations as HeadlandTurnEnv.step, and is reweighted according to how closely it matches the observation.
The speed and steering observed at the end of the step are also used to predict the motion (teacher forcing
within the step): so speed, steering and motion each depend only on their own parameters. When few particles
with weight remain, they are resampled; before each decision they are moved with Metropolis-Hastings evaluating
everything seen in the episode (resample-move: Gilks and Berzuini, 2001; IBIS: Chopin, 2002). The number of sweeps
comes from a fixed budget of simulated steps: many at the start, when the history is short, and at least one.

Prior distribution (fixed before seeing results):
  - vehicle: in units of the training range (0 = minimum, 1 = maximum), normal with mean 0.5 and standard
    deviation 0.5, truncated to the range widened by its width on each side (not below 0.02 s for the time
    constants). It covers out-of-distribution vehicles without knowing them;
  - unmodelled dynamics: as in training, each effect off with probability 1/2; on, uniform between 0 and
    its maximum (MAX_UNMODELED). Delay of 0 steps with probability 1/2 and of 1, 2 or 3 otherwise.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG, V_DEADBAND  # noqa: E402
from headland_rl.envs.params import DomainRanges  # noqa: E402
from headland_rl.envs.unmodeled import MAX_UNMODELED  # noqa: E402

D_ABS = math.radians(DEFAULT_DELTA_ABS_DEG)
VEH = ("L", "delta_max_deg", "tau_v", "tau_delta")
UNM = ("slope_bias_mps", "slip_long", "backlash_deg", "lag_speed_gain", "deadband_mps")
U_LO = np.array([-1.0, -1.0, -0.2, -0.3])  # in units of the training range
U_HI = np.array([2.0, 2.0, 2.0, 2.0])
MAX_DELAY = 3
NV, NU = len(VEH), len(UNM)
# Kinematic residual (residual()): prior standard deviation of each coefficient. Position: scale error of the
# forward motion, lateral slip and drift in x and y (all in m per m travelled). Heading: rotation per metre
# travelled, curvature error (1/m) and unsigned rotation per metre. Fixed in advance, not tuned to anything.
PRIOR_POS = np.array([0.15, 0.10, 0.10, 0.10])
PRIOR_HEADING = np.array([0.03, 0.06, 0.03])


class VehicleFilter:
    """Particle filter over (vehicle, unmodelled dynamics).

    observe(...) (observe) with each transition; rejuvenate() (rejuvenate) before planning; hypotheses(m) returns
    vehicles to imagine (the maximum a posteriori one and m - 1 samples from the posterior)."""

    def __init__(self, dt: float, v_max: float, v_rev: float, ranges: DomainRanges | None = None, n: int = 512,
                 sigma: tuple[float, float, float, float] = (0.006, 0.0015, 0.015, 0.015),
                 budget: int = 307_200, max_sweeps: int = 20, seed: int = 0,
                 noise: tuple[float, float, float, float] | None = None):
        """sigma: model tolerance in (position [m], heading [rad], speed [m/s], steering [rad]) per step
        (chosen on the training library with F_pert driving: with a third of it, it gets it right later).
        budget: budget of particles x history steps evaluated in each rejuvenation (by default, 2 sweeps with
        512 particles and 300 steps); gives between 1 and max_sweeps sweeps.
        noise: standard deviation of the sensor noise, in the same units as sigma, if known (data
        sheet). Each transition compares two noisy measurements (before and after the step), so the
        tolerance becomes sqrt(sigma^2 + 2 noise^2). Without this, with real sensors the filter attributes the noise
        to the vehicle and runs out of particles."""
        r = ranges or DomainRanges()
        self.dt, self.v_max, self.v_rev = dt, v_max, v_rev
        # v_max and v_rev are the scale of the normalised actions (those of the fixed vehicle); v_lim and vr_lim,
        # the maximum speeds of the vehicle being driven (by default, the same)
        self.v_lim, self.vr_lim = v_max, v_rev
        self.lo = np.array([getattr(r, k)[0] for k in VEH], float)
        self.w = np.array([getattr(r, k)[1] for k in VEH], float) - self.lo
        self.umax = np.array([getattr(MAX_UNMODELED, k) for k in UNM], float)
        if noise is not None:
            sigma = tuple(math.sqrt(s * s + 2.0 * r * r) for s, r in zip(sigma, noise))
        self.sp, self.sth, self.sv, self.sd = sigma
        self.n, self.budget, self.max_sweeps = int(n), int(budget), int(max_sweeps)
        self.rng = np.random.default_rng(seed)
        self.reset()

    # ------------------------------------------------------------------ prior
    def _prior(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        U = np.empty((n, NV + NU))
        V = self.rng.normal(0.5, 0.5, (n, NV))
        while True:  # truncated normal by rejection
            out_of_range = (V < U_LO) | (V > U_HI)
            if not out_of_range.any():
                break
            V[out_of_range] = self.rng.normal(0.5, 0.5, int(out_of_range.sum()))
        U[:, :NV] = V
        U[:, NV:] = np.where(self.rng.random((n, NU)) < 0.5, 0.0, self.rng.random((n, NU)))
        ret = np.where(self.rng.random(n) < 0.5, 0, self.rng.integers(1, MAX_DELAY + 1, n))
        return U, ret

    @staticmethod
    def _logprior(U: np.ndarray, ret: np.ndarray) -> np.ndarray:
        """Log prior up to constants. Effects off (0) and on have the same mass (1/2) and the
        'on' state is uniform on (0, 1], so only the vehicle, the delay and the bounds count."""
        inside = ((U[:, :NV] >= U_LO) & (U[:, :NV] <= U_HI)).all(1) & ((U[:, NV:] >= 0) & (U[:, NV:] <= 1)).all(1)
        inside &= (ret >= 0) & (ret <= MAX_DELAY)
        lp = -0.5 * (((U[:, :NV] - 0.5) / 0.5) ** 2).sum(1) + np.where(ret == 0, math.log(0.5), math.log(1 / 6))
        return np.where(inside, lp, -np.inf)

    def reset(self) -> None:
        self.U, self.ret = self._prior(self.n)
        self.lw = np.zeros(self.n)  # log-weights
        self.LL = np.zeros(self.n)  # log-likelihood of everything seen
        self.bl = np.zeros(self.n)  # wheel angle with backlash (the environment starts at 0)
        self.h: dict[str, list] = {k: [] for k in ("x", "y", "th", "v", "d", "gear", "x1", "y1", "th1", "v1", "d1")}
        self.acc: list[np.ndarray] = []  # normalised actions sent
        self.scale = 2.38 / math.sqrt(NV + NU)
        self.acceptance = np.nan

    # ------------------------------------------------------------------ physics
    def physical_params(self, U: np.ndarray) -> dict:
        """Physical parameters of each particle (arrays (n,)); `understeer` always 0 (it is in the wheelbase)."""
        veh = self.lo + U[:, :NV] * self.w
        un = U[:, NV:] * self.umax
        return {"L": veh[:, 0], "delta_max": np.radians(veh[:, 1]), "tau_v": veh[:, 2], "tau_delta": veh[:, 3],
                **{k: un[:, i] for i, k in enumerate(UNM)}, "understeer": np.zeros(len(U))}

    def _loglik(self, U: np.ndarray, ret: np.ndarray, bl0: np.ndarray, t0: int, residuals: bool = False):
        """Log-likelihood of transitions t0..T-1 for each particle, and backlash angle at the end.
        With residuals=True it instead returns what each particle does not explain about the motion (see residual())."""
        h = {k: np.asarray(v[t0:], float) for k, v in self.h.items()}
        T = len(h["x"])
        p = self.physical_params(U)
        col = lambda k: p[k][:, None]  # noqa: E731
        # effective commands: the one sent `retardo` (delay) steps ago (zeros before the episode)
        A = np.concatenate([np.zeros((MAX_DELAY, 2)), np.asarray(self.acc, float)])
        a = A[MAX_DELAY + t0 + np.arange(T)[None, :] - ret[:, None]]  # (n, T, 2)
        v_cmd = np.clip(np.where(a[..., 0] >= 0, a[..., 0] * self.v_max, a[..., 0] * self.v_rev), -self.vr_lim,
                        self.v_lim)
        dl = col("delta_max")
        d_cmd = np.clip(a[..., 1] * D_ABS, -dl, dl)
        db = col("deadband_mps")
        v_cmd = np.where((db > 0) & (np.abs(v_cmd) < db), 0.0, v_cmd)
        # gear change: while the opposite direction is requested, set-point 0
        want = np.where(v_cmd > V_DEADBAND, 1, np.where(v_cmd < -V_DEADBAND, -1, 0))
        vt = np.where((want != 0) & (want != h["gear"][None]), 0.0, v_cmd)
        sl = col("slope_bias_mps")
        vt = np.where((sl > 0) & (vt != 0.0), vt - sl * np.sin(h["th"])[None], vt)
        a_v = 1.0 - np.exp(-self.dt / np.maximum(col("tau_v"), 1e-6))
        v_p = np.clip(h["v"][None] + (vt - h["v"][None]) * a_v, -self.vr_lim, self.v_lim)
        tau_d = col("tau_delta") * (1.0 + col("lag_speed_gain") * np.abs(h["v"])[None] / self.v_lim)
        a_d = 1.0 - np.exp(-self.dt / np.maximum(tau_d, 1e-6))
        d_p = np.clip(h["d"][None] + (d_cmd - h["d"][None]) * a_d, -dl, dl)
        # backlash with the observed steering (without backlash, the wheels follow the steering)
        b = np.radians(p["backlash_deg"])
        bl = np.asarray(bl0, float).copy()
        d_ef = np.empty((len(U), T))
        for j in range(T):
            dj = h["d1"][j]
            bl = np.where(dj > bl + b, dj - b, np.where(dj < bl - b, dj + b, bl))
            d_ef[:, j] = bl
        v_disp = h["v1"][None] * (1.0 - col("slip_long"))
        x_p = h["x"][None] + v_disp * np.cos(h["th"])[None] * self.dt
        y_p = h["y"][None] + v_disp * np.sin(h["th"])[None] * self.dt
        th_p = h["th"][None] + (v_disp / col("L")) * np.tan(d_ef) * self.dt
        r_th = (h["th1"][None] - th_p + math.pi) % (2 * math.pi) - math.pi
        if residuals:
            # besides what residual() uses: what the physics predicts for speed and steering, and with which
            # commands (experiment 16: correction of the actuator response)
            return {"rx": h["x1"][None] - x_p, "ry": h["y1"][None] - y_p, "rth": r_th, "v": h["v1"], "th": h["th"],
                    "d": d_ef, "v_p": v_p, "d_p": d_p, "vt": vt, "d_cmd": d_cmd, "v0": h["v"], "d0": h["d"],
                    "d1": h["d1"], "gear": h["gear"]}
        ll = -0.5 * (((h["x1"][None] - x_p) ** 2 + (h["y1"][None] - y_p) ** 2) / self.sp ** 2
                     + (r_th / self.sth) ** 2 + ((h["v1"][None] - v_p) / self.sv) ** 2
                     + ((h["d1"][None] - d_p) / self.sd) ** 2)
        return ll.sum(1), bl

    # ------------------------------------------------------------------ filter
    def observe(self, s0: np.ndarray, gear0: int, action: np.ndarray, s1: np.ndarray) -> None:
        """Transition: state (x, y, th, v, delta) and gear before sending `action` (normalised); state after."""
        for k, val in zip(("x", "y", "th", "v", "d"), s0):
            self.h[k].append(float(val))
        for k, val in zip(("x1", "y1", "th1", "v1", "d1"), s1):
            self.h[k].append(float(val))
        self.h["gear"].append(int(gear0))
        self.acc.append(np.clip(np.asarray(action, float), -1.0, 1.0))
        ll, self.bl = self._loglik(self.U, self.ret, self.bl, len(self.acc) - 1)
        self.lw += ll
        self.LL += ll

    def weights(self) -> np.ndarray:
        w = np.exp(self.lw - self.lw.max())
        return w / w.sum()

    def ess(self) -> float:
        w = self.weights()
        return float(1.0 / np.sum(w ** 2))

    def rejuvenate(self) -> None:
        """If few particles with weight remain, systematic resampling; then Metropolis-Hastings sweeps
        (as many as fit in the budget, between 1 and max_sweeps).

        In each sweep, each particle proposes one of three moves: random walk of the continuous parameters
        that are on, with the covariance of the cloud (60 %), switching an unmodelled effect on or off (25 %)
        or changing the delay by one step (15 %)."""
        if not self.acc:
            return
        w = self.weights()
        media = w @ self.U
        C = (self.U - media).T @ ((self.U - media) * w[:, None]) + 1e-6 * np.eye(NV + NU)
        Lc = np.linalg.cholesky(C)
        if self.ess() < self.n / 2:
            u0 = (self.rng.random() + np.arange(self.n)) / self.n
            idx = np.minimum(np.searchsorted(np.cumsum(w), u0), self.n - 1)
            self.U, self.ret, self.LL, self.bl = self.U[idx], self.ret[idx], self.LL[idx], self.bl[idx]
            self.lw = np.zeros(self.n)
        lp = self._logprior(self.U, self.ret)
        acc = []
        n_b = int(np.clip(self.budget // (self.n * len(self.acc)), 1, self.max_sweeps))
        for _ in range(n_b):
            kind = self.rng.choice(3, self.n, p=[0.6, 0.25, 0.15])
            U2, r2 = self.U.copy(), self.ret.copy()
            # random walk (effects that are off stay off; leaving (0, 1] is rejected)
            rw = kind == 0
            step = self.scale * self.rng.normal(size=(int(rw.sum()), NV + NU)) @ Lc.T
            step[:, NV:] *= self.U[rw, NV:] > 0
            U2[rw] += step
            U2[rw, NV:] = np.where(self.U[rw, NV:] > 0, np.where(U2[rw, NV:] <= 0, -1.0, U2[rw, NV:]), 0.0)
            # switch an effect on (uniform on (0, 1]) or off: the acceptance ratio is the likelihood ratio
            tg = np.flatnonzero(kind == 1)
            j = NV + self.rng.integers(0, NU, len(tg))
            U2[tg, j] = np.where(self.U[tg, j] > 0, 0.0, 1.0 - self.rng.random(len(tg)))
            # delay +-1
            rr = kind == 2
            r2[rr] += self.rng.choice([-1, 1], int(rr.sum()))
            lp2 = self._logprior(U2, r2)
            ok = np.isfinite(lp2)
            LL2 = np.full(self.n, -np.inf)
            bl2 = self.bl.copy()
            if ok.any():
                LL2[ok], bl2[ok] = self._loglik(U2[ok], r2[ok], np.zeros(int(ok.sum())), 0)
            a = np.log(self.rng.random(self.n)) < (LL2 + lp2) - (self.LL + lp)
            # the move leaves the posterior invariant: the particle's weight does not change (its LL does)
            self.U[a], self.ret[a], self.LL[a], self.bl[a], lp[a] = U2[a], r2[a], LL2[a], bl2[a], lp2[a]
            acc.append(a[rw].mean() if rw.any() else np.nan)
        self.acceptance = float(np.nanmean(acc)) if np.isfinite(acc).any() else np.nan
        if np.isfinite(self.acceptance):
            self.scale *= 0.7 if self.acceptance < 0.15 else (1.3 if self.acceptance > 0.5 else 1.0)
            self.scale = float(np.clip(self.scale, 0.02, 3.0))

    # ------------------------------------------------------------------ self-supervised residual
    def residual(self, n_min: int = 20) -> np.ndarray:
        """What the filter's best vehicle does NOT explain about the motion, learned from what was seen in the episode.

        The filter can only explain the effects it knows. Here a first-order kinematic correction is fitted,
        without labels, to the one-step prediction error of the most probable vehicle:
          position:  dx, dy = dt * (a v [cos, sin] + b v [-sin, cos] + [cx, cy] |v|)
          heading:   dth    = dt * (e0 v + e1 v tan(delta) + e2 |v|)
        (a: the vehicle moves more or less than the wheels dictate; b: it slides sideways; cx, cy: drift in a
        fixed direction; e0: it turns even with the steering straight; e1: it turns more or less than expected;
        e2: it always deviates to the same side.) It is a Bayesian linear regression: the noise is the filter's
        tolerance and the coefficients start at zero with PRIOR_POS and PRIOR_HEADING, so with little data or a lot
        of noise the correction stays close to zero. Returns (a, b, cx, cy, e0, e1, e2)."""
        if len(self.acc) < n_min:
            return np.zeros(7)
        return self._residual_post()[0]

    def _residual_post(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Posterior mean of the 7 residual coefficients and the precision matrices of the position ones
        (4 x 4) and the heading ones (3 x 3). With no transitions yet, the prior distribution."""
        Ap, Ar = np.diag(1.0 / PRIOR_POS ** 2), np.diag(1.0 / PRIOR_HEADING ** 2)
        if not self.acc:
            return np.zeros(7), Ap, Ar
        j = int(np.argmax(self.LL + self._logprior(self.U, self.ret)))
        r = self._loglik(self.U[j:j + 1], self.ret[j:j + 1], np.zeros(1), 0, residuals=True)
        v, th, d = r["v"], r["th"], r["d"][0]
        c, s, av, z = np.cos(th), np.sin(th), np.abs(v), np.zeros_like(v)
        F = self.dt * np.concatenate([np.stack([v * c, -v * s, av, z], 1), np.stack([v * s, v * c, z, av], 1)])
        y = np.concatenate([r["rx"][0], r["ry"][0]])
        Ap = F.T @ F / self.sp ** 2 + Ap
        w_pos = np.linalg.solve(Ap, F.T @ y / self.sp ** 2)
        G = self.dt * np.stack([v, v * np.tan(d), av], 1)
        Ar = G.T @ G / self.sth ** 2 + Ar
        w_heading = np.linalg.solve(Ar, G.T @ r["rth"][0] / self.sth ** 2)
        return np.concatenate([w_pos, w_heading]), Ap, Ar

    def residual_samples(self, m: int, n_min: int = 20) -> np.ndarray:
        """(m, 7): row 0 is residual() (what is used today); the others are samples from the posterior
        distribution of the coefficients given everything seen (the prior, if nothing has been seen yet). They let
        the imagined vehicles also reflect how much is known about the correction (experiment 16)."""
        media, Ap, Ar = self._residual_post()
        out = np.tile(media, (m, 1))
        out[0] = self.residual(n_min)
        if m > 1:
            # sample from N(mean, A^-1): mean + L^-T z, with A = L L^T
            zp, zr = self.rng.normal(size=(m - 1, 4)), self.rng.normal(size=(m - 1, 3))
            out[1:, :4] += np.linalg.solve(np.linalg.cholesky(Ap).T, zp.T).T
            out[1:, 4:] += np.linalg.solve(np.linalg.cholesky(Ar).T, zr.T).T
        return out

    # ------------------------------------------------------------------ estimates
    def vehicle_mean(self) -> np.ndarray:
        """Posterior mean of the 4 vehicle parameters, normalised like mu[3:7] (training range)."""
        return self.weights() @ self.U[:, :NV]

    def hypotheses(self, m: int) -> list[dict]:
        """m vehicles to imagine: the maximum a posteriori one and m - 1 samples from the posterior.
        Each one: L, delta_max [rad], tau_v, tau_delta, the fields of UnmodeledDynamics and `clearance` (current
        wheel angle with backlash)."""
        lp = self.LL + self._logprior(self.U, self.ret)
        sel = [int(np.argmax(lp))]
        if m > 1:
            sel += self.rng.choice(self.n, m - 1, p=self.weights()).tolist()
        p = self.physical_params(self.U[sel])
        out = []
        for i, j in enumerate(sel):
            d = {k: float(v[i]) for k, v in p.items()}
            d["delay_steps"] = int(self.ret[j])
            d["clearance"] = float(self.bl[j])
            out.append(d)
        return out
