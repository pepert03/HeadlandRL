"""Correction with a learned basis (experiment 16, part B): the physics plus what the physics does not explain.

What the filter's most likely vehicle does NOT explain about each step is written as five residuals:
  r_v, r_d            response of speed and steering (observed minus what the physics predicts)
  r_long, r_lat, r_th longitudinal and lateral displacement (in the vehicle frame) and yaw
Each residual is a linear combination of some functions of the state: the 7 hand-written ones of
VehicleFilter.residual (only for displacement and yaw) plus those given by a small network trained before driving.
While driving only the coefficients are fitted, with a closed-form Bayesian linear regression, as today; it yields
the mean and the uncertainty (ALPaCA: Harrison, Sharma and Pavone, 2018).

Four independent regressions:
  position (r_long and r_lat together: they share the drift), heading, speed and steering.
Without a network (Base.hand_only) the position and heading ones are exactly VehicleFilter._residual_post.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "10_rollout"))
from identifier import PRIOR_POS, PRIOR_HEADING  # noqa: E402
from simulator import D_ABS  # noqa: E402

N_ZA, N_ZK = 7, 4  # inputs of the actuator network and of the kinematics network
REGIMES = ("pos", "heading", "v", "d")
SIGMA0 = {"pos": 0.006, "heading": 0.0015, "v": 0.015, "d": 0.015}  # filter tolerances per step
NPZ_KEY = {"pos": "pos", "heading": "rumbo", "v": "v", "d": "d"}  # name of each regression in the saved weights


def z_act(v0, d0, vf, df, vt, dcmd, gear, vn: float) -> np.ndarray:
    """Inputs for the actuator response: state before the step, what the physics predicts and the command."""
    return np.stack([v0 / vn, d0 / D_ABS, vf / vn, df / D_ABS, (vt - v0) / vn, (dcmd - d0) / D_ABS,
                     np.asarray(gear, float) + 0.0 * v0], -1)


def z_kin(v1, d_ef, th, vn: float) -> np.ndarray:
    """Inputs for displacement and yaw: speed and wheel angle it moves with, and heading."""
    return np.stack([v1 / vn, np.tan(d_ef), np.sin(th), np.cos(th)], -1)


class Base:
    """Basis functions (hand-written + network) and Bayesian regression of the coefficients."""

    def __init__(self, dt: float, vn: float, weights: dict | None = None):
        self.dt, self.vn = float(dt), float(vn)
        p = weights or {}
        self.red_k = [np.asarray(p[k], float) for k in ("K1", "k1", "K2", "k2")] if "K1" in p else None
        self.red_a = [np.asarray(p[k], float) for k in ("A1", "a1", "A2", "a2")] if "A1" in p else None
        self.kk = self.red_k[2].shape[1] if self.red_k else 0
        self.ka = self.red_a[2].shape[1] if self.red_a else 0
        self.sigma = {r: float(p.get(f"sigma_{NPZ_KEY[r]}", SIGMA0[r])) for r in REGIMES}
        # prior precision of each coefficient: those of the hand-written functions are today's
        self.prior = {
            "pos": np.concatenate([1.0 / PRIOR_POS ** 2, np.asarray(p.get("prior_pos", np.zeros(0)), float)]),
            "heading": np.concatenate([1.0 / PRIOR_HEADING ** 2, np.asarray(p.get("prior_rumbo", np.zeros(0)), float)]),
            "v": np.asarray(p.get("prior_v", np.zeros(0)), float),
            "d": np.asarray(p.get("prior_d", np.zeros(0)), float)}
        assert len(self.prior["pos"]) == 4 + 2 * self.kk and len(self.prior["heading"]) == 3 + self.kk
        assert len(self.prior["v"]) == len(self.prior["d"]) == ((N_ZA + self.ka) if self.red_a else 0)

    @classmethod
    def hand_only(cls, dt: float, vn: float) -> "Base":
        return cls(dt, vn, None)

    @classmethod
    def load(cls, path: str | Path, dt: float, vn: float, cin: bool = True) -> "Base":
        """cin=False (experiment 18): only the actuator part. Displacement and yaw keep the hand-written
        functions, their tolerance and their priors, i.e. exactly today's correction."""
        outside = () if cin else ("K1", "k1", "K2", "k2", "prior_pos", "prior_rumbo", "sigma_pos", "sigma_rumbo")
        with np.load(path) as f:
            return cls(dt, vn, {k: f[k] for k in f.files if k not in outside})

    # ------------------------------------------------------------------ basis functions
    @staticmethod
    def _red(z: np.ndarray, W) -> np.ndarray:
        return np.tanh(np.tanh(z @ W[0] + W[1]) @ W[2] + W[3])

    def f_kin(self, zk: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Functions of r_long, r_lat and r_th for each row of zk: (N, 4 + 2k), (N, 4 + 2k) and (N, 3 + k)."""
        v = zk[..., 0] * self.vn
        av, s, c, tg, z = np.abs(v), zk[..., 2], zk[..., 3], zk[..., 1], np.zeros_like(v)
        dt = self.dt
        lon = [dt * v, z, dt * av * c, dt * av * s]
        lat = [z, dt * v, -dt * av * s, dt * av * c]
        yaw = [dt * v, dt * v * tg, dt * av]
        if self.kk:
            # the network ones are multiplied by the distance travelled in the step: when stopped there is nothing to correct
            f = (dt * v)[..., None] * self._red(zk, self.red_k)
            zero = np.zeros_like(f)
            return (np.concatenate([np.stack(lon, -1), f, zero], -1), np.concatenate([np.stack(lat, -1), zero, f], -1),
                    np.concatenate([np.stack(yaw, -1), f], -1))
        return np.stack(lon, -1), np.stack(lat, -1), np.stack(yaw, -1)

    def f_act(self, za: np.ndarray) -> np.ndarray | None:
        """Functions of r_v and r_d: (N, 7 + k), the raw inputs and the network ones. None without an actuator network."""
        if not self.red_a:
            return None
        return np.concatenate([za, self._red(za, self.red_a)], -1)

    # ------------------------------------------------------------------ regression
    def posterior(self, za: np.ndarray | None, zk: np.ndarray | None, Y: np.ndarray | None,
                  var_extra: dict | None = None) -> dict:
        """With T steps seen (za (T, 7), zk (T, 4), Y (T, 5) = r_v, r_d, r_long, r_lat, r_th): mean and precision
        matrix of the coefficients of each regression. Without steps (None), the prior.
        var_extra: variance added to the tolerance of each regression, {regression: variance}. It is that of the
        sensor noise (see noise_variance): without it, with real sensors the regression fits the noise."""
        out = {}
        sig2 = {r: self.sigma[r] ** 2 + float((var_extra or {}).get(r, 0.0)) for r in REGIMES}
        T = 0 if Y is None else len(Y)
        if T:
            lon, lat, yaw = self.f_kin(zk)
            fa = self.f_act(za)
            data = {"pos": (np.concatenate([lon, lat]), np.concatenate([Y[:, 2], Y[:, 3]])), "heading": (yaw, Y[:, 4]),
                     "v": (fa, Y[:, 0]), "d": (fa, Y[:, 1])}
        for r in REGIMES:
            A = np.diag(self.prior[r])
            w = np.zeros(len(A))
            if T and len(A):
                X, y = data[r]
                A = X.T @ X / sig2[r] + A
                w = np.linalg.solve(A, X.T @ y / sig2[r])
            out[r] = (w, A)
        return out

    def samples(self, post: dict, m: int, rng: np.random.Generator | None = None) -> dict:
        """Coefficients for m imagined vehicles, {regression: (m, p)}: row 0 is the mean; the others, samples
        from the posterior (the mean again if `rng` is not given)."""
        out = {}
        for r in REGIMES:
            w, A = post[r]
            W = np.tile(w, (m, 1))
            if rng is not None and m > 1 and len(w):
                W[1:] += np.linalg.solve(np.linalg.cholesky(A).T, rng.normal(size=(m - 1, len(w))).T).T
            out[r] = W
        return out

    def hook(self, W: dict) -> "Hook":
        return Hook(self, W)


class Hook:
    """Applies the correction inside BatchSim, with one set of coefficients per copy (W: {regression: (K, p)})."""

    def __init__(self, base: Base, W: dict):
        self.b, self.W = base, W

    def actuators(self, sim, v, d, v_t, d_cmd, a_d):
        b = self.b
        if not b.red_a:
            return v, d
        f = b.f_act(z_act(sim.v, sim.d, v, d, v_t, d_cmd, sim.gear, b.vn))
        v = v + (f * self.W["v"]).sum(1)
        d = d + (f * self.W["d"]).sum(1)
        return (np.minimum(np.maximum(v, -sim.v_rev), sim.v_max), np.minimum(np.maximum(d, -sim.d_lim), sim.d_lim))

    def kinematics(self, sim, x, y, th, v, d_eff, cth, sth):
        lon, lat, yaw = self.b.f_kin(z_kin(v, d_eff, sim.th, self.b.vn))
        rl, rt = (lon * self.W["pos"]).sum(1), (lat * self.W["pos"]).sum(1)
        return x + rl * cth - rt * sth, y + rl * sth + rt * cth, th + (yaw * self.W["heading"]).sum(1)


def noise_variance(pf) -> dict:
    """What the sensor noise adds to the tolerance of each regression: the filter's (which already includes it,
    VehicleFilter(noise=...)) minus the noise-free one."""
    return {"pos": max(pf.sp ** 2 - SIGMA0["pos"] ** 2, 0.0), "heading": max(pf.sth ** 2 - SIGMA0["heading"] ** 2, 0.0),
            "v": max(pf.sv ** 2 - SIGMA0["v"] ** 2, 0.0), "d": max(pf.sd ** 2 - SIGMA0["d"] ** 2, 0.0)}


def filter_residuals(pf) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """(za, zk, Y) of everything seen in the episode, relative to the filter's most likely vehicle. None without steps."""
    if not pf.acc:
        return None
    j = int(np.argmax(pf.LL + pf._logprior(pf.U, pf.ret)))
    r = pf._loglik(pf.U[j:j + 1], pf.ret[j:j + 1], np.zeros(1), 0, residuals=True)
    c, s = np.cos(r["th"]), np.sin(r["th"])
    rx, ry = r["rx"][0], r["ry"][0]
    Y = np.stack([r["v"] - r["v_p"][0], r["d1"] - r["d_p"][0], rx * c + ry * s, -rx * s + ry * c, r["rth"][0]], 1)
    za = z_act(r["v0"], r["d0"], r["v_p"][0], r["d_p"][0], r["vt"][0], r["d_cmd"][0], r["gear"], pf.v_max)
    zk = z_kin(r["v"], r["d"][0], r["th"], pf.v_max)
    return za, zk, Y

