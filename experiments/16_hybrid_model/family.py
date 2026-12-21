"""TRAINING perturbation family for the learned basis (experiment 16, part B) and data generator.

The basis is trained without labels: it only has to predict what the physics does not explain about the next step.
That requires vehicles that depart from the physics in many ways. This family generates them at random. On purpose
it does NOT contain the effects of the exam's reserved dynamics as written there (rate-limited steering, shorter
steering stop on one side, misaligned wheels, drift in a fixed direction, heading jolts): they are used afterwards
to measure whether what was learned works for something it has not seen.

Each simulator copy carries its own perturbation (each effect active with probability p, at least one):
  steering   command gain, faster or slower response moving away from centre than returning, friction
             (does not move if the command is very close) and non-linear command
  speed      different gain forwards and backwards, and accelerating different from braking
  motion     lateral slip with curvature, different curvature on each side, heading pull with the square of
             speed, advance that depends on heading (side slope), different advance forwards and backwards,
             and per-step noise

  uv run python experiments/16_hybrid_model/family.py --scenarios 400 --copies 64 --out runs/modelo16/data.npz
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from basis import z_act, z_kin  # noqa: E402
from simulator import D_ABS, ALIVE, Actors, BatchSim  # noqa: E402

N_EFFECTS = 12


class EffectFamily:
    """BatchSim hook: applies each copy's perturbation and, if requested, records inputs and residuals."""

    def __init__(self, k: int, rng: np.random.Generator, vn: float, p: float = 0.4, level: float = 1.0,
                 record: bool = True):
        on = rng.random((k, N_EFFECTS)) < p
        sin = ~on.any(1)
        on[sin, rng.integers(0, N_EFFECTS, int(sin.sum()))] = True
        u = lambda j, lo, hi: np.where(on[:, j], rng.uniform(lo, hi, k), 0.0) * level  # noqa: E731
        e = lambda j: np.where(on[:, j], rng.uniform(0.5, 1.5, k), 1.0)  # noqa: E731
        self.g_d, self.kd_out, self.kd_in = u(0, -0.2, 0.2), e(1), e(1)
        self.q_d, self.c_d = u(2, 0.0, math.radians(1.5)), u(3, -0.15, 0.15)
        self.g_vf, self.g_vr, self.kv_ac, self.kv_fr = u(4, -0.15, 0.15), u(4, -0.15, 0.15), e(5), e(5)
        self.beta, self.gam_i, self.gam_d = u(6, -0.15, 0.15), u(7, -0.15, 0.15), u(7, -0.15, 0.15)
        self.e2, self.s_c, self.th0 = u(8, -0.06, 0.06), u(9, 0.0, 0.15), rng.uniform(0, 2 * math.pi, k)
        self.a_f, self.a_r = u(10, -0.15, 0.15), u(10, -0.15, 0.15)
        self.n_p, self.n_th = u(11, 0.0, 0.003), u(11, 0.0, math.radians(0.1))
        self.rng, self.vn, self.k = rng, vn, k
        self.reg = {"za": [], "zk": [], "Y": [], "alive": []} if record else None

    def _response(self, sim, v_t, d_cmd, a_d):
        """Speed and steering after the step, with each copy's perturbation."""
        v0, d0 = sim.v, sim.d
        cmd = d_cmd * (1.0 + self.g_d) * (1.0 + self.c_d * np.abs(d_cmd) / D_ABS)
        a = 1.0 - (1.0 - a_d) ** np.where(np.abs(cmd) > np.abs(d0), self.kd_out, self.kd_in)
        d_a = np.where(np.abs(cmd - d0) < self.q_d, d0, d0 + (cmd - d0) * a)
        d_a = np.minimum(np.maximum(d_a, -sim.d_lim), sim.d_lim)
        tgt = v_t * (1.0 + np.where(v_t >= 0, self.g_vf, self.g_vr))
        a = 1.0 - (1.0 - sim.a_v) ** np.where(np.abs(tgt) > np.abs(v0), self.kv_ac, self.kv_fr)
        v_a = np.minimum(np.maximum(v0 + (tgt - v0) * a, -sim.v_rev), sim.v_max)
        return v_a, d_a

    def actuators(self, sim, v, d, v_t, d_cmd, a_d):
        v0, d0 = sim.v, sim.d
        v_a, d_a = self._response(sim, v_t, d_cmd, a_d)
        if self.reg is not None:
            self.reg["za"].append(z_act(v0, d0, v, d, v_t, d_cmd, sim.gear, self.vn))
            self._ra = (v_a - v, d_a - d)
        return v_a, d_a

    def kinematics(self, sim, x, y, th, v, d_eff, cth, sth):
        dt, tg = sim.dt, np.tan(d_eff)
        z = self.rng.normal(size=(3, self.k))
        r_th = np.where(tg > 0, self.gam_i, self.gam_d) * (th - sim.th) + self.e2 * v * np.abs(v) * dt + self.n_th * z[0]
        r_lat = self.beta * v * tg * dt + self.n_p * z[1]
        r_lon = (self.s_c * np.cos(sim.th - self.th0) + np.where(v >= 0, self.a_f, self.a_r)) * v * dt + self.n_p * z[2]
        if self.reg is not None:
            self.reg["zk"].append(z_kin(v, d_eff, sim.th, self.vn))
            self.reg["Y"].append(np.stack([self._ra[0], self._ra[1], r_lon, r_lat, r_th], -1))
            self.reg["alive"].append(sim.status == ALIVE)
        return x + r_lon * cth - r_lat * sth, y + r_lon * sth + r_lat * cth, th + r_th

    def data(self) -> dict:
        """{za (K, T, 7), zk (K, T, 4), Y (K, T, 5), M (K, T)}: what was recorded, one row per copy."""
        return {"za": np.stack(self.reg["za"], 1), "zk": np.stack(self.reg["zk"], 1), "Y": np.stack(self.reg["Y"], 1),
                "M": np.stack(self.reg["alive"], 1)}


class LimitEffectFamily(EffectFamily):
    """The training family plus LIMIT-type effects (experiment 18), which the first one lacked: what cost the most
    manoeuvres with the reserved dynamics was exactly what the basis had not seen in any form.
      steering stop  each side of the steering reaches up to 30 % less, separately
      slow steering  the steering actuator does not exceed a rate (12-60 degrees/s)
      speed limit    the maximum speed is up to 20 % lower, different forwards and backwards
    Note: the first two are of the same type as two of the exam's reserved effects (shorter stop on one side and
    rate-limited steering), with other ranges. With this family the basis HAS ALREADY SEEN that type of effect: what
    it measures with the reserved dynamics is no longer "something it has not seen" in the steering part."""

    def __init__(self, k: int, rng: np.random.Generator, vn: float, p: float = 0.4, level: float = 1.0,
                 record: bool = True):
        super().__init__(k, rng, vn, p, level, record)
        on = rng.random((k, 3)) < p
        self.lim_i = np.where(on[:, 0], rng.uniform(0.0, 0.3, k), 0.0) * level
        self.lim_d = np.where(on[:, 0], rng.uniform(0.0, 0.3, k), 0.0) * level
        self.rate = np.where(on[:, 1], np.radians(rng.uniform(12.0, 60.0, k)), np.inf)
        self.top_f = np.where(on[:, 2], rng.uniform(0.0, 0.2, k), 0.0) * level
        self.top_r = np.where(on[:, 2], rng.uniform(0.0, 0.2, k), 0.0) * level

    def _response(self, sim, v_t, d_cmd, a_d):
        v_a, d_a = super()._response(sim, v_t, d_cmd, a_d)
        top = self.rate * sim.dt
        d_a = np.minimum(np.maximum(d_a, sim.d - top), sim.d + top)
        d_a = np.minimum(np.maximum(d_a, -sim.d_lim * (1.0 - self.lim_d)), sim.d_lim * (1.0 - self.lim_i))
        v_a = np.minimum(np.maximum(v_a, -sim.v_rev * (1.0 - self.top_r)), sim.v_max * (1.0 - self.top_f))
        return v_a, d_a


class ReservedEffects(EffectFamily):
    """The exam's RESERVED dynamics as a hook, with the same formulas as BatchSim with `rv`
    (tests/test_hybrid_model.py), recording inputs and residuals. Only to MEASURE how the basis predicts what it
    has not seen (predict.py); never for training."""

    def __init__(self, k: int, rng: np.random.Generator, vn: float, level: float = 1.0, record: bool = True,
                 fixed_items: list | None = None):
        from headland_rl.envs.held_out import sample_reserved

        rs = fixed_items or [sample_reserved(rng, level) for _ in range(k)]
        g = lambda c: np.array([getattr(r, c) for r in rs], float)  # noqa: E731
        self.rate, self.asym = np.radians(g("steer_rate_deg_s")), g("steer_asym")
        self.steer_off, self.gain = np.radians(g("steer_offset_deg")), 1.0 + g("speed_gain")
        angle = np.radians(g("drift_dir_deg"))
        self.drx, self.dry, self.yaw = g("drift_mps") * np.cos(angle), g("drift_mps") * np.sin(angle), np.radians(g("yaw_noise_dps"))
        self.rng, self.vn, self.k = rng, vn, k
        self.reg = {"za": [], "zk": [], "Y": [], "alive": []} if record else None

    def actuators(self, sim, v, d, v_t, d_cmd, a_d):
        top = self.rate * sim.dt
        d_a = np.where(top > 0, np.minimum(np.maximum(d, sim.d - top), sim.d + top), d)
        d_a = np.minimum(np.maximum(d_a, -sim.d_lim * (1.0 + np.minimum(self.asym, 0.0))),
                         sim.d_lim * (1.0 - np.maximum(self.asym, 0.0)))
        if self.reg is not None:
            self.reg["za"].append(z_act(sim.v, sim.d, v, d, v_t, d_cmd, sim.gear, self.vn))
            self._ra = (np.zeros_like(v), d_a - d)
        return v, d_a

    def kinematics(self, sim, x, y, th, v, d_eff, cth, sth):
        dt = sim.dt
        v_disp = v * sim._k_slip * self.gain
        kk = np.abs(v) / sim.v_max
        x2 = sim.x + v_disp * cth * dt + self.drx * kk * dt
        y2 = sim.y + v_disp * sth * dt + self.dry * kk * dt
        th2 = sim.th + (v_disp / sim.L) * np.tan(d_eff + self.steer_off) * sim._k_sub * dt
        if (self.yaw > 0).any():
            th2 = th2 + self.yaw * kk * dt * self.rng.normal(size=self.k)
        if self.reg is not None:
            self.reg["zk"].append(z_kin(v, d_eff, sim.th, self.vn))
            dx, dy = x2 - x, y2 - y
            self.reg["Y"].append(np.stack([self._ra[0], self._ra[1], dx * cth + dy * sth, -dx * sth + dy * cth,
                                           th2 - th], -1))
            self.reg["alive"].append(sim.status == ALIVE)
        return x2, y2, th2


def generate(n_scen: int, copies: int, steps: int, run_seed: int, models: list, unmodelled_level: float = 0.5,
            sigma_noise: float = 0.25, hook=None) -> dict:
    """Drives `copies` perturbed vehicles in each of `n_scen` scenarios with the given policies (plus block-wise
    noise, to vary what is visited) and returns the inputs and residuals of each copy. `hook`: the perturbation
    class (by default, the training family)."""
    from headland_rl.envs.headland_env import HeadlandTurnEnv
    from headland_rl.envs.unmodeled import NAMES, sample_unmodeled
    from headland_rl.envs.wrappers import NormalizedActions

    rng = np.random.default_rng(run_seed)
    act = Actors(models)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    out = {k: [] for k in ("za", "zk", "Y", "M")}
    K = copies
    for e in range(n_scen):
        obs, _ = env.reset(seed=run_seed * 100_000 + e)
        fv = b.fixed_vehicle
        sim = BatchSim(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time, (fv.v_max, fv.v_rev_max))
        uns = [sample_unmodeled(rng, unmodelled_level).as_dict() for _ in range(K)]
        fam = (hook or EffectFamily)(K, rng, fv.v_max)
        sim.hook = fam
        sim.load(K, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches,
                   un={c: np.array([float(u[c]) for u in uns]) for c in NAMES})
        idx = rng.integers(0, len(models), K)
        noise = np.repeat(rng.normal(0.0, sigma_noise, (K, steps // 10 + 1, 2)), 10, axis=1)[:, :steps]
        noise *= rng.random((K, 1, 1)) < 0.7  # three in every ten copies, without noise
        o = np.empty((K, obs.shape[0]))
        o[:, 12:] = obs[12:]
        for t in range(steps):
            sim.obs(out=o)
            sim.step(np.clip(act(o, idx) + noise[:, t], -1.0, 1.0))
        if not fam.reg["Y"]:
            continue
        d = fam.data()
        missing = steps - d["M"].shape[1]  # the simulator stops advancing when all copies have finished
        if missing > 0:
            d = {k: np.concatenate([v, np.zeros((K, missing) + v.shape[2:], v.dtype)], 1) for k, v in d.items()}
        good_runs = d["M"].sum(1) >= 60
        for k in out:
            out[k].append(d[k][good_runs].astype(np.float32 if k != "M" else bool))
    return {k: np.concatenate(v) for k, v in out.items()}


def main() -> None:
    from stable_baselines3 import PPO

    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", type=int, default=400)
    ap.add_argument("--copies", type=int, default=64)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=16)
    ap.add_argument("--policies", default="runs/E_pert/seed_{k}/best_model.zip")
    ap.add_argument("--out", default="runs/modelo16/data.npz")
    ap.add_argument("--limits", action="store_true", help="family with limit-type effects (experiment 18)")
    args = ap.parse_args()
    models = [PPO.load(ROOT / args.policies.format(k=k), device="cpu") for k in range(10)
               if (ROOT / args.policies.format(k=k)).exists()]
    d = generate(args.scenarios, args.copies, args.steps, args.seed, models,
                hook=LimitEffectFamily if args.limits else None)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **d)
    Y = d["Y"][d["M"]]
    print(f"{len(d['M'])} vehicles, {int(d['M'].sum())} steps; standard deviation of the residuals "
          f"(v, steering, longitudinal, lateral, heading): {np.array2string(Y.std(0), precision=4)} -> {out}")


if __name__ == "__main__":
    main()
