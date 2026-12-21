"""Batched internal simulator and numpy policies for the rollout (experiment 10).

BatchSim steps K copies of the NOMINAL vehicle at once: bicycle model with first-order delays,
gear change, full footprint and the vineyard map, without unmodelled dynamics. It reproduces
HeadlandTurnEnv.step step by step with `unmodeled` set to zero and position steering command (checked by
tests/test_rollout.py). It is what the vehicle "imagines" with the map and its vehicle estimate.
Optionally, each copy can have its own unmodelled dynamics and its own vehicle (wheelbase, maximum
steering and time constants), to imagine several possible vehicles in the same batch.

Actors stacks K SB3 MLP policies (E_pert: 19 -> 64 -> 64 -> 2, tanh) to evaluate them in a single pass.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from headland_rl.envs.geometry import _footprint_local  # noqa: E402
from headland_rl.envs.headland_env import DEFAULT_DELTA_ABS_DEG, V_DEADBAND, V_STOP  # noqa: E402
from headland_rl.envs.params import EpisodeParams  # noqa: E402

D_ABS = math.radians(DEFAULT_DELTA_ABS_DEG)  # steering scale in NormalizedActions
ALIVE, SUCCESS, COLLISION, TIMEOUT = 0, 1, 2, 3


class BatchSim:
    """K nominal vehicles in the same vineyard. Normalised actions in [-1, 1] (like NormalizedActions)."""

    def __init__(self, params: EpisodeParams, dt: float, max_steps: int, pos_tol: float, ang_tol: float,
                 min_gear_time: float = 0.0, v_norm: tuple[float, float] = (0.83, 0.5)):
        veh, crop = params.vehicle, params.crop
        self.dt, self.max_steps, self.pos_tol, self.ang_tol = dt, max_steps, pos_tol, ang_tol
        self.min_gear_time = min_gear_time
        self.vn, self.vr = v_norm  # v_max and v_rev_max of the fixed vehicle (NormalizedActions)
        self.v_max, self.v_rev, self.d_lim, self.L = veh.v_max, veh.v_rev_max, veh.delta_max, veh.L
        self.gear_time, self.tau_delta = veh.gear_switch_time, veh.tau_delta
        self.a_v = 1.0 - math.exp(-dt / max(veh.tau_v, 1e-6))
        self.a_d = 1.0 - math.exp(-dt / max(veh.tau_delta, 1e-6))
        local = _footprint_local(veh.L, veh.front_overhang, veh.rear_overhang, veh.width, 0.05)
        self.lx, self.ly = local[:, 0][None], local[:, 1][None]
        self.fo, self.ro, self.width = veh.front_overhang, veh.rear_overhang, veh.width
        self.rs, self.H = crop.row_spacing, crop.headland_width
        self.top, self.depth, self.xm = crop.headland_width + crop.y_margin_top, crop.crop_depth, crop.x_margin
        self.xg = crop.n_lanes * crop.row_spacing
        self.fh = (crop.row_spacing - crop.row_width) / 2.0
        # oblique alley end (CropParams.end_angle_deg): the rows end at y = x_row * tb and the headland edge
        # is parallel to that line, at `top` measured perpendicularly (see envs/geometry.py)
        angle = math.radians(getattr(crop, "end_angle_deg", 0.0))
        self.tb = math.tan(angle) if angle else 0.0
        self.sec = math.sqrt(1.0 + self.tb * self.tb)
        self.goal = np.array([self.xg, self.xg * self.tb, -math.pi / 2.0])
        # learned kinematic correction (VehicleFilter.residual): (a, b, cx, cy, e0, e1, e2) or None
        self.correction = None
        # experiment 16: object (hook) with actuators(sim, v, d, v_t, d_cmd, a_d) -> (v, d) and kinematics(sim, x, y,
        # th, v, d_eff, cos, sin) -> (x, y, th), applied after the physics of each step (only with `un`). They receive
        # what the physics predicts and return what happens; sim.v, sim.d, sim.th... are still those before the step.
        # Used by the correction with a learned base and by the family of perturbations it is trained with
        self.hook = None

    def load(self, k: int, state: np.ndarray, gear: int, gear_timer: float, time_in_gear: float, steps: int,
               n_switches: int = 0, un: dict | None = None, commands: np.ndarray | None = None,
               clearance: float | np.ndarray | None = None, veh: dict | None = None, rv: dict | None = None,
               rng_rv: np.random.Generator | None = None, bias: np.ndarray | None = None) -> None:
        """The K copies start from the same state (that of the real vehicle).

        `rv` (optional, with `un`): exact HELD-OUT dynamics, {ReservedDynamics field: scalar or array (K,)}.
        Only used to measure the ceiling of a perfect internal model (experiment 16); the heading jolts
        are drawn with `rng_rv` (without it, they are not imagined).
        `bias` (K, 2), optional: position error (bias) assumed in each copy (experiment 16, part D). The
        given state is the MEASURED one; copy k is actually at (x, y) - bias[k], and collisions and arrival
        are checked with that position. The policies still see the measured position (obs).

        Unmodelled-dynamics hypotheses (optional): `un` = {UnmodeledDynamics field: array (K,)}, one per
        copy. `commands` (D, 2): last normalised actions sent, the most recent last (they feed the
        delay); `clearance`: effective wheel angle with backlash (by default, the steering angle).
        `veh` (optional): vehicle of each copy, {L, delta_max [rad], tau_v, tau_delta: array (K,)}; replaces
        the one in `params` (the footprint changes with the wheelbase)."""
        if veh is not None:
            self._vehicles(k, veh)
        s = np.asarray(state, np.float64)
        self.x, self.y, self.th, self.v, self.d = (np.full(k, s[i]) for i in range(5))
        self.sx = self.sy = 0.0
        if bias is not None:
            sg = np.asarray(bias, np.float64)
            self.sx, self.sy = sg[:, 0].copy(), sg[:, 1].copy()
            self.x, self.y = self.x - self.sx, self.y - self.sy
        self.gear = np.full(k, int(gear))
        self.gtimer = np.full(k, float(gear_timer))
        self.tig = np.full(k, float(time_in_gear))
        self.steps = np.full(k, int(steps))
        self.nsw = np.full(k, int(n_switches))
        self.status = np.zeros(k, int)  # ALIVE / SUCCESS / COLLISION / TIMEOUT
        self.reason = np.zeros(k, int)  # 1 top edge, 2 bottom edge, 3 side, 4 row
        self.margin = np.full(k, np.inf)  # minimum clearance to any limit over the simulated span [m]
        self.row = np.full(k, np.inf)  # minimum clearance to the rows (like the environment's min_row_dist)
        self.n = np.zeros(k, int)  # simulated steps
        self._o = np.empty((k, 12))
        self.un = None
        if un is not None:
            self.un = {c: np.broadcast_to(np.asarray(v, np.float64), (k,)).copy() for c, v in un.items()}
            u = self.un
            self.delay = u["delay_steps"].astype(int)
            self._db, self._sl, self._lag = u["deadband_mps"], u["slope_bias_mps"], u["lag_speed_gain"]
            self._db_on, self._sl_on = self._db > 0, self._sl > 0
            self._b = np.radians(u["backlash_deg"])
            self._b_on = self._b > 0
            self._k_slip, self._k_sub = 1.0 - u["slip_long"], 1.0 - u["understeer"]
            dmax = int(self.delay.max()) if k else 0
            # circular command queue (v_cmd, delta_cmd): between steps, B[:, (p - j) % D] is the one sent j + 1
            # steps ago; when applying a step, p advances and B[:, p] is the current one. Before the episode, zeros
            # (like the environment's queue)
            self._D, self._p = dmax + 1, 0
            self.B = np.zeros((k, dmax + 1, 2))
            if commands is not None and dmax > 0:
                o = np.asarray(commands, np.float64)[::-1][:dmax]  # most recent first
                v, d = self._physics_list(np.broadcast_to(o[None], (k,) + o.shape))
                slot = (-np.arange(len(o))) % self._D
                self.B[:, slot, 0], self.B[:, slot, 1] = v, d
            self._rows = np.arange(k)
            self.bl = np.broadcast_to(np.asarray(self.d if clearance is None else clearance, np.float64), (k,)).copy()
        self.rv = None
        if rv is not None and un is not None:
            g = {c: np.broadcast_to(np.asarray(v, np.float64), (k,)).copy() for c, v in rv.items()}
            dl = np.broadcast_to(np.asarray(self.d_lim, np.float64), (k,))
            self._rate = np.radians(g["steer_rate_deg_s"]) * self.dt  # maximum actuator rotation in one step
            self._rate_on = self._rate > 0
            self._d_lo = -dl * (1.0 + np.minimum(g["steer_asym"], 0.0))
            self._d_hi = dl * (1.0 - np.maximum(g["steer_asym"], 0.0))
            self._off, self._gain = np.radians(g["steer_offset_deg"]), 1.0 + g["speed_gain"]
            angle = np.radians(g["drift_dir_deg"])
            self._drx, self._dry = g["drift_mps"] * np.cos(angle), g["drift_mps"] * np.sin(angle)
            self._yaw = np.radians(g["yaw_noise_dps"])
            self._rng_rv = rng_rv if (rng_rv is not None and bool((self._yaw > 0).any())) else None
            self.rv = g

    def _vehicles(self, k: int, veh: dict) -> None:
        """One vehicle per copy: wheelbase, maximum steering and time constants; footprint from the wheelbase."""
        g = {c: np.broadcast_to(np.asarray(veh[c], np.float64), (k,)).copy() for c in ("L", "delta_max", "tau_v",
                                                                                       "tau_delta")}
        self.L, self.d_lim, self.tau_delta = g["L"], g["delta_max"], g["tau_delta"]
        self.a_v = 1.0 - np.exp(-self.dt / np.maximum(g["tau_v"], 1e-6))
        self.a_d = 1.0 - np.exp(-self.dt / np.maximum(g["tau_delta"], 1e-6))
        footprints = {Lv: _footprint_local(float(Lv), self.fo, self.ro, self.width, 0.05) for Lv in np.unique(self.L)}
        P = max(len(f) for f in footprints.values())
        self.lx, self.ly = np.empty((k, P)), np.empty((k, P))
        for Lv, f in footprints.items():  # padded by repeating the last point to stack different footprints
            f = np.vstack([f, np.repeat(f[-1:], P - len(f), axis=0)])
            m = self.L == Lv
            self.lx[m], self.ly[m] = f[:, 0], f[:, 1]

    def _physics_list(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Normalised actions (K, ..., 2) -> commands v_cmd and delta_cmd clipped to the vehicle limits."""
        a0, a1 = a[..., 0], a[..., 1]
        v = np.minimum(np.maximum(np.where(a0 >= 0, a0 * self.vn, a0 * self.vr), -self.v_rev), self.v_max)
        dl = self.d_lim if np.ndim(self.d_lim) == 0 else self.d_lim.reshape((-1,) + (1,) * (a.ndim - 2))
        return v, np.minimum(np.maximum(a1 * D_ABS, -dl), dl)

    def obs(self, out: np.ndarray | None = None) -> np.ndarray:
        """Base observation (K, 12), like HeadlandTurnEnv._get_obs. With `out` (K, >= 12), it is written into its
        first 12 columns (no copies)."""
        o = self._o if out is None else out
        dth = (self.goal[2] - self.th + math.pi) % (2 * math.pi) - math.pi
        xm, ym = self.x + self.sx, self.y + self.sy  # what the vehicle measures (with the assumed position error)
        o[:, 0], o[:, 1], o[:, 2], o[:, 3] = xm, ym, np.cos(self.th), np.sin(self.th)
        o[:, 4], o[:, 5], o[:, 6], o[:, 7] = self.v, self.d, self.goal[0] - xm, self.goal[1] - ym
        o[:, 8], o[:, 9], o[:, 10] = np.cos(dth), np.sin(dth), self.gear
        o[:, 11] = self.gtimer / max(self.gear_time, 1e-6)
        return o

    def step(self, a: np.ndarray) -> None:
        """Advances the alive copies by one step with the normalised actions a (K, 2). Finished copies do not
        change (whatever is computed for them is discarded)."""
        alive = self.status == ALIVE
        if not alive.any():
            return
        all_alive = bool(alive.all())
        dt = self.dt
        v_cmd, d_cmd = self._physics_list(np.minimum(np.maximum(np.asarray(a, np.float64), -1.0), 1.0))
        if self.un is not None:
            # command delay and throttle dead band
            self._p = (self._p + 1) % self._D
            self.B[:, self._p, 0], self.B[:, self._p, 1] = v_cmd, d_cmd
            r = (self._p - self.delay) % self._D
            v_cmd, d_cmd = self.B[self._rows, r, 0], self.B[self._rows, r, 1]
            v_cmd = np.where(self._db_on & (np.abs(v_cmd) < self._db), 0.0, v_cmd)
        # gear change (HeadlandTurnEnv.step)
        want = np.where(v_cmd > V_DEADBAND, 1, np.where(v_cmd < -V_DEADBAND, -1, 0))
        sw = (want != 0) & (want != self.gear)
        v_t = np.where(sw, 0.0, v_cmd)
        can = sw & (np.abs(self.v) < V_STOP) & (self.tig >= self.min_gear_time - 1e-9)
        gt = np.where(sw, np.where(can, self.gtimer + dt, self.gtimer), 0.0)
        done_flag = can & (gt >= self.gear_time - 1e-9)
        gear = np.where(done_flag, want, self.gear)
        gt = np.where(done_flag, 0.0, gt)
        tig = np.where(done_flag, 0.0, self.tig) + dt
        nsw = self.nsw + done_flag
        # first-order actuators and bicycle kinematics
        cth, sth = np.cos(self.th), np.sin(self.th)
        if self.un is None:
            v = self.v + (v_t - self.v) * self.a_v
            d = self.d + (d_cmd - self.d) * self.a_d
            d = np.minimum(np.maximum(d, -self.d_lim), self.d_lim)
            v = np.minimum(np.maximum(v, -self.v_rev), self.v_max)
            x = self.x + v * cth * dt
            y = self.y + v * sth * dt
            th = self.th + (v / self.L) * np.tan(d) * dt
        else:  # same formulas as HeadlandTurnEnv.step with the unmodelled dynamics
            a_d = 1.0 - np.exp(-dt / np.maximum(self.tau_delta * (1.0 + self._lag * np.abs(self.v) / self.v_max),
                                                1e-6))
            v_t = np.where(self._sl_on & (v_t != 0.0), v_t - self._sl * sth, v_t)
            v = self.v + (v_t - self.v) * self.a_v
            d = self.d + (d_cmd - self.d) * a_d
            if self.rv is None:
                d = np.minimum(np.maximum(d, -self.d_lim), self.d_lim)
            else:  # held-out: the actuator does not turn faster than its limit and one end stop may be shorter
                d = np.where(self._rate_on, np.minimum(np.maximum(d, self.d - self._rate), self.d + self._rate), d)
                d = np.minimum(np.maximum(d, self._d_lo), self._d_hi)
            v = np.minimum(np.maximum(v, -self.v_rev), self.v_max)
            if self.hook is not None:  # what the physics does not explain about the speed and steering response
                v, d = self.hook.actuators(self, v, d, v_t, d_cmd, a_d)
            b = self._b
            bl = np.where(d > self.bl + b, d - b, np.where(d < self.bl - b, d + b, self.bl))
            self.bl = np.where(self._b_on, bl, self.bl)
            d_eff = np.where(self._b_on, self.bl, d)
            v_disp = v * self._k_slip
            if self.rv is not None:  # held-out: off-centre wheels and forward motion different from what the wheels dictate
                d_eff = d_eff + self._off
                v_disp = v_disp * self._gain
            x = self.x + v_disp * cth * dt
            y = self.y + v_disp * sth * dt
            th = self.th + (v_disp / self.L) * np.tan(d_eff) * self._k_sub * dt
            if self.rv is not None:  # held-out: drift and heading jolts, proportional to speed
                kk = np.abs(v) / self.v_max
                x = x + self._drx * kk * dt
                y = y + self._dry * kk * dt
                if self._rng_rv is not None:
                    th = th + self._yaw * kk * dt * self._rng_rv.normal(size=len(th))
            if self.hook is not None:  # ... and of the displacement and rotation
                x, y, th = self.hook.kinematics(self, x, y, th, v, d_eff, cth, sth)
        if self.correction is not None:
            # what the model does not explain, according to what was seen in the episode (same formulas as residual())
            ra, rb, rcx, rcy, re0, re1, re2 = np.asarray(self.correction).T  # (7,) shared or (K, 7), one per copy
            av = np.abs(v)
            x = x + dt * (ra * v * cth - rb * v * sth + rcx * av)
            y = y + dt * (ra * v * sth + rb * v * cth + rcy * av)
            th = th + dt * (re0 * v + re1 * v * np.tan(d if self.un is None else d_eff) + re2 * av)
        th = (th + math.pi) % (2 * math.pi) - math.pi
        steps = self.steps + 1
        # full footprint: collision and clearances
        c, s = np.cos(th)[:, None], np.sin(th)[:, None]
        px = x[:, None] + c * self.lx - s * self.ly
        py = y[:, None] + s * self.lx + c * self.ly
        pmin, pmax = px.min(1), px.max(1)
        side = (pmin < -self.xm) | (pmax > self.xg + self.xm)
        dc = np.abs(px - np.round(px / self.rs) * self.rs)
        if self.tb == 0.0:
            top = (py > self.top).any(1)
            bot = (py < -self.depth).any(1)
            crop = py < 0.0
            free_above = self.top - py.max(1)
        else:  # oblique alley end, like check_footprint_collision
            rel = py - px * self.tb
            top = (rel > self.top * self.sec).any(1)
            bot = (rel < -self.depth).any(1)
            crop = py < (np.floor(px / self.rs) + 0.5) * self.rs * self.tb
            free_above = self.top - rel.max(1) / self.sec  # perpendicular distance to the headland edge
        vine = (crop & (dc > self.fh)).any(1)
        col = top | bot | side | vine
        reason = np.where(top, 1, np.where(bot, 2, np.where(side, 3, np.where(vine, 4, 0))))
        row = np.where(crop.any(1), np.maximum(0.0, np.where(crop, self.fh - dc, np.inf).min(1)), np.inf)
        margin = np.minimum(np.minimum(np.minimum(row, free_above), pmin + self.xm),
                            self.xg + self.xm - pmax)
        dpos = np.hypot(x - self.goal[0], y - self.goal[1])
        dth = np.abs((th - self.goal[2] + math.pi) % (2 * math.pi) - math.pi)
        success = (dpos < self.pos_tol) & (dth < self.ang_tol) & ~col
        ended = np.where(success, SUCCESS, np.where(col, COLLISION, np.where(steps >= self.max_steps, TIMEOUT, ALIVE)))
        # only the alive copies change
        new_items = (("x", x), ("y", y), ("th", th), ("v", v), ("d", d), ("gear", gear), ("gtimer", gt),
                  ("tig", tig), ("nsw", nsw), ("steps", steps), ("status", ended), ("reason", reason))
        if all_alive:
            for k, val in new_items:
                setattr(self, k, val)
            self.row = np.minimum(self.row, row)
            self.margin = np.minimum(self.margin, margin)
            self.n = self.n + 1
        else:
            for k, val in new_items:
                setattr(self, k, np.where(alive, val, getattr(self, k)))
            self.row = np.where(alive, np.minimum(self.row, row), self.row)
            self.margin = np.where(alive, np.minimum(self.margin, margin), self.margin)
            self.n = self.n + alive

    def dpos(self) -> np.ndarray:
        return np.hypot(self.x - self.goal[0], self.y - self.goal[1])


class Actors:
    """K stacked SB3 MLP policies (tanh, observation not normalised); deterministic output clipped to
    [-1, 1], like PPO.predict(deterministic=True) with gSDE."""

    def __init__(self, models: list):
        def g(m, k):
            return m.policy.state_dict()[k].detach().cpu().numpy().astype(np.float64)

        self.W1 = np.stack([g(m, "mlp_extractor.policy_net.0.weight").T for m in models])
        self.b1 = np.stack([g(m, "mlp_extractor.policy_net.0.bias") for m in models])
        self.W2 = np.stack([g(m, "mlp_extractor.policy_net.2.weight").T for m in models])
        self.b2 = np.stack([g(m, "mlp_extractor.policy_net.2.bias") for m in models])
        self.W3 = np.stack([g(m, "action_net.weight").T for m in models])
        self.b3 = np.stack([g(m, "action_net.bias") for m in models])

    def __call__(self, obs: np.ndarray, idx: np.ndarray) -> np.ndarray:
        h = np.tanh(np.einsum("ki,kij->kj", obs, self.W1[idx]) + self.b1[idx])
        h = np.tanh(np.einsum("ki,kij->kj", h, self.W2[idx]) + self.b2[idx])
        return np.clip(np.einsum("ki,kij->kj", h, self.W3[idx]) + self.b3[idx], -1.0, 1.0)
