"""Gymnasium environment HeadlandTurn-v0 (base version, no trained models).

Model (from the report):
  state: pose (x, y, theta) + actuators (v, delta)
  inputs: v_cmd, delta_cmd
  x_dot = v cos(theta), y_dot = v sin(theta), theta_dot = (v/L) tan(delta)
  v_dot = (v_cmd - v)/tau_v, delta_dot = (delta_cmd - delta)/tau_delta
  |delta| <= delta_max, -v_rev_max <= v <= v_max, R_min = L/tan(delta_max)
  (the report says 0 <= v; reversing is allowed because the nominal case
  has no forward-only manoeuvre, see VehicleParams.v_rev_max)

Geometry:
  - start lane at x=0, target at x=n_lanes*row_spacing
  - crop line at y=0; headland at 0<=y<=H; crop at y<0
  - start (0,0,pi/2), goal (x_goal,0,-pi/2)

The reward is v3 (Euclidean progress + dominant terminal terms).
It is documented in phase 4 (reward definition) of the plan.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import replace
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .geometry import (
    check_footprint_collision,
    feasibility_margin,
    footprint_min_row_distance,
    footprint_points,
    goal_pose,
    is_likely_infeasible,
    pose_errors,
    start_pose,
    wrap_angle,
)
from .dubins import dubins_path_length, dubins_reference_poses
from .params import CropParams, DomainRanges, EpisodeParams, InitNoise, VehicleParams
from .randomization import DRMode, sample_episode_params
from .held_out import NOMINAL_GPS, NOMINAL_SENSOR, GpsError, ReservedDynamics, SensorNoise, sample_reserved
from .unmodeled import MAX_UNMODELED, UnmodeledDynamics, sample_unmodeled


DEFAULT_DELTA_ABS_DEG = 35.0  # action-space ceiling (fixed for DR)
V_STOP = 0.02  # [m/s] below this the vehicle is considered stopped (gear change)
V_DEADBAND = 0.05  # [m/s] a smaller |v_cmd| does not request a gear change


class HeadlandTurnEnv(gym.Env):
    """Parameterisable headland-turn environment."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}

    def __init__(
        self,
        dr_mode: DRMode | str = DRMode.FIXED,
        privileged: bool = False,
        dt: float = 0.05,
        max_steps: int = 1000,
        fixed_vehicle: VehicleParams | None = None,
        fixed_crop: CropParams | None = None,
        ranges: DomainRanges | None = None,
        init_noise: InitNoise | None = None,
        pos_tol: float = 0.30,
        ang_tol_deg: float = 10.0,
        curr_pos_0: float = 2.0,
        curr_ang_0_deg: float = 90.0,
        curr_speed_0: float = 0.4,
        curr_speed_1: float = 0.83,
        # reward v3 weights (phase 4): Euclidean progress + terminal terms.
        # (v2 used Dubins progress, which penalises reversing; see step)
        w_progress: float = 3.0,
        w_angle: float = 0.0,
        w_time: float = 0.01,
        w_smooth: float = 0.005,
        success_bonus: float = 100.0,
        collision_penalty: float = -25.0,
        # intermediate bonus (once per episode) for entering a wide zone
        # around the goal: guides discovery without changing the strict
        # definition of success (pos_tol / ang_tol).
        zone_bonus: float = 10.0,
        zone_pos: float = 1.0,
        zone_ang_deg: float = 45.0,
        # progress along the reference (only if reference_poses is given):
        # also counts the reversing segment as progress, which the Euclidean term penalises
        w_ref_progress: float = 0.0,
        ref_tol: float = 0.5,
        ref_ang_tol_deg: float = 60.0,
        # cost per gear change (metric 11: segments); prevents oscillation
        w_gear_switch: float = 0.0,
        # extra cost of each gear change from the `max_segments`-th onwards, i.e. of each surplus segment
        # (experiment 39, part E). 0 = no limit (the usual behaviour)
        w_extra_segment: float = 0.0,
        max_segments: int = 5,
        # minimum time in each gear [s]: before it elapses, asking for the opposite
        # direction only brakes (no change). 0 = no limit (original behaviour)
        min_gear_time: float = 0.0,
        # rate-commanded steering [degrees/s]: if > 0, the second action is not the
        # steering position but how much it moves (fraction of this maximum); the current
        # command is appended to the observation. 0 = position command (original)
        steer_rate_deg_s: float = 0.0,
        v_max_cap: float | None = None,
        reference_poses: np.ndarray | list | None = None,
        # scenario library with its guide paths (steps B-F): if given, each
        # training episode uses a scenario and a reference from it
        scenario_library: str | None = None,
        # library plans with a safety margin (experiments/09_hybrid/plan_margins.py):
        # if given, they replace the margin-free guide path in the reward and in backplay
        ref_plans: str | None = None,
        # UNMODELLED dynamics (experiments 01/02/06): fixed for all episodes
        # (`unmodeled`) or sampled at each reset with `unmodeled_level` in (0, 1];
        # reset(options={"unmodeled": ...}) fixes it for one episode.
        unmodeled: UnmodeledDynamics | None = None,
        unmodeled_level: float = 0.0,
        # with privileged=True, appends the 7 unmodelled-dynamics values
        # (normalised by their maximum) to the privileged vector: oracle E_lat
        privileged_unmodeled: bool = False,
        # robustness evaluation (envs/held_out.py): dynamics unknown to both training and the filter, and
        # sensor noise. Fixed (`held_out`, `sensor`), by level at each reset (`*_level`) or via
        # reset(options={"held_out": ..., "sensor": ...}). With everything at zero, the usual simulator.
        held_out: ReservedDynamics | None = None,
        held_out_level: float = 0.0,
        sensor: SensorNoise | None = None,
        sensor_level: float = 0.0,
        # (lo, hi): the sensor-noise level is drawn at each reset in this range (training with noise,
        # experiment 31). Without it, nothing changes
        sensor_range: tuple[float, float] | None = None,
        # localisation errors that are not white noise (GpsError): fixed or by level (1 = NOMINAL_GPS)
        gps: GpsError | None = None,
        gps_level: float = 0.0,
        # alternative physics for moving the vehicle (experiment 20): 'bicycle' (the usual bicycle model) or
        # 'mujoco' (four-wheeled rigid body in an independent physics engine, envs/mujoco_physics.py). `terrain_level`:
        # grip, slope and rolling resistance drawn at each reset (0 = firm and flat), or reset(options={"terrain"})
        physics: str = "bicycle",
        terrain_level: float = 0.0,
        # (lo, hi): the terrain level is drawn at each reset in this range (training in MuJoCo, experiment 21)
        terrain_range: tuple[float, float] | None = None,
        # experiment 34: terrain family ('field' = field, the usual one; 'mud' (mud) and 'hillside' (hillside)
        # have never been used for training, envs/mujoco_physics.py)
        terrain_family: str = "field",
        # False: the privileged vector is not clipped to [0, 1] outside the training ranges
        clip_privileged: bool = True,
        # library scenarios not used for training (held out for validation)
        library_exclude: list[int] | None = None,
        render_mode: str | None = None,
    ):
        super().__init__()
        self.dr_mode = DRMode(dr_mode)
        self._unmodeled_fixed = unmodeled
        self.unmodeled_level = unmodeled_level
        self.unmodeled = unmodeled or UnmodeledDynamics()
        self._held_out_fixed = held_out
        self.held_out_level = held_out_level
        self.held_out = held_out or ReservedDynamics()
        self._res_on = self.held_out.active()
        self._sensor_fixed = sensor
        self.sensor_level = sensor_level
        self.sensor_range = None if sensor_range is None else (float(sensor_range[0]), float(sensor_range[1]))
        self.sensor = sensor or SensorNoise()
        self._gps_fixed = gps
        self.gps_level = gps_level
        self.gps = gps or GpsError()
        self._gps_on = self.gps.active()
        self._rng_gps: np.random.Generator = np.random.default_rng()
        self._rng_res: np.random.Generator = np.random.default_rng()
        self._rng_sensor: np.random.Generator = np.random.default_rng()
        assert physics in ("bicycle", "mujoco")
        self.physics_name, self.terrain_level = physics, float(terrain_level)
        self._physics, self.terrain = None, None
        self.terrain_range = None if terrain_range is None else (float(terrain_range[0]), float(terrain_range[1]))
        self.terrain_family = str(terrain_family)
        self._rng_ter: np.random.Generator = np.random.default_rng()
        self.mirror = False  # left turn: the real world is the mirror image of what is simulated
        self.clip_privileged = bool(clip_privileged)
        self._cmd_queue: deque = deque()
        self._bl_delta = 0.0  # effective wheel angle with backlash
        self.privileged = privileged
        self.privileged_unmodeled = privileged and privileged_unmodeled
        self.dt = dt
        self.max_steps = max_steps
        self.fixed_vehicle = fixed_vehicle or VehicleParams()
        self.fixed_crop = fixed_crop or CropParams()
        self.ranges = ranges or DomainRanges()
        self.init_noise = init_noise or InitNoise()
        self.pos_tol = pos_tol
        self.ang_tol = math.radians(ang_tol_deg)
        # Strict tolerances (protocol metric) + curriculum starting point
        # (training only; evaluation uses the strict ones).
        self._pos_tol_strict = pos_tol
        self._ang_tol_strict = math.radians(ang_tol_deg)
        self._curr_pos_0 = curr_pos_0
        self._curr_ang_0 = math.radians(curr_ang_0_deg)
        self._cur_pos = pos_tol
        self._cur_ang = math.radians(ang_tol_deg)
        # Backplay (phase 4): with the curriculum active, the spawn is sampled
        # U(u_min, u_max) along the reference (mixed with rehearsal: the floor
        # u_min recedes but easy segments are always revisited).
        # Without curriculum (evaluation): always the real start.
        self._curr_on = False
        self._u_min = 0.0
        self._u_max = 1.0
        self._frontier_p = 0.8  # fraction of episodes at the frontier (rest: rehearsal)
        self.w_progress = w_progress
        self.w_angle = w_angle
        self.w_time = w_time
        self.w_smooth = w_smooth
        self.success_bonus = success_bonus
        self.collision_penalty = collision_penalty
        self.zone_bonus = zone_bonus
        self.zone_pos = zone_pos
        self.zone_ang = math.radians(zone_ang_deg)
        self._zone_given = False
        self.w_ref_progress = w_ref_progress
        self.ref_tol = ref_tol
        self.ref_ang_tol = math.radians(ref_ang_tol_deg)
        self.w_gear_switch = w_gear_switch
        self.w_extra_segment, self.max_segments = float(w_extra_segment), int(max_segments)
        self.min_gear_time = float(min_gear_time)
        self.steer_rate = math.radians(float(steer_rate_deg_s))
        self._delta_cmd = 0.0
        self._time_in_gear = 0.0
        # Training speed cap (curriculum): limits v_cmd below vehicle.v_max at
        # the start so that random exploration survives long enough to
        # discover the manoeuvre.
        self._v_cap = v_max_cap
        # Fraction of the gear-change time applied (curriculum: 0 -> 1).
        # Outside the curriculum (evaluation) always 1: the real time.
        self._gear_scale = 1.0
        self._speed_0 = curr_speed_0
        self._speed_1 = curr_speed_1
        # Optional expert reference for backplay (e.g. 3-point turn): if given,
        # the spawn uses these poses instead of the Dubins reference.
        self._fixed_ref = None if reference_poses is None else np.asarray(reference_poses, dtype=np.float64)
        self._set_reference(self._fixed_ref)
        self._library = None
        if scenario_library is not None:
            from .library import ScenarioLibrary

            self._library = ScenarioLibrary(scenario_library)
            # with no exclusions, _lib_pool[i] == i: scenario sampling is unchanged
            outside = set(int(i) for i in (library_exclude or []))
            self._lib_pool = np.array([i for i in range(len(self._library)) if i not in outside], dtype=int)
        self._ref_planes = None
        if ref_plans is not None:
            plans = np.load(ref_plans)
            self._ref_planes = (plans["poses"].astype(np.float64), plans["offsets"])
            if self._library is not None and len(self._ref_planes[1]) != len(self._library) + 1:
                raise ValueError(f"{ref_plans}: {len(self._ref_planes[1]) - 1} plans for "
                                 f"{len(self._library)} library scenarios")
        self._scenario_idx = -1
        self._ref_idx = 0
        self._at_frontier = True
        self.render_mode = render_mode

        # FIXED action space (so that SB3 does not change between DR episodes):
        # [v_cmd in [-v_rev_max, v_max], delta_cmd in [-35, +35] deg].
        # v<0 = reverse (essential: the nominal case admits no forward-only
        # manoeuvre). It is clipped to the episode limits.
        # v_max and v_rev_max are not randomised: they come from the fixed vehicle.
        d_abs = math.radians(DEFAULT_DELTA_ABS_DEG)
        v_hi = self.fixed_vehicle.v_max
        v_lo = -self.fixed_vehicle.v_rev_max
        self.action_space = spaces.Box(
            low=np.array([v_lo, -d_abs], dtype=np.float32),
            high=np.array([v_hi, d_abs], dtype=np.float32),
            dtype=np.float32,
        )

        # Base observation (12 dims):
        # [x, y, cos(th), sin(th), v, delta, dx_goal, dy_goal, cos(dth), sin(dth),
        #  gear (+1/-1), progress of the ongoing gear change [0,1]]
        # If privileged=True, the 7 true params normalised to [0,1] are appended.
        base_low = np.array(
            [-10, -10, -1, -1, v_lo, -d_abs, -20, -20, -1, -1, -1, 0], dtype=np.float32
        )
        base_high = np.array(
            [20, 20, 1, 1, v_hi, d_abs, 20, 20, 1, 1, 1, 1], dtype=np.float32
        )
        if privileged:
            n_priv = 14 if self.privileged_unmodeled else 7
            low = np.concatenate([base_low, np.zeros(n_priv, dtype=np.float32)])
            high = np.concatenate([base_high, np.ones(n_priv, dtype=np.float32)])
        else:
            low, high = base_low, base_high
        if self.steer_rate > 0:  # current steering command, at the end
            low = np.concatenate([low, np.array([-d_abs], dtype=np.float32)])
            high = np.concatenate([high, np.array([d_abs], dtype=np.float32)])
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        self._rng: np.random.Generator = np.random.default_rng()
        self.params: EpisodeParams = EpisodeParams(
            vehicle=self.fixed_vehicle, crop=self.fixed_crop
        )
        self._state = np.zeros(5, dtype=np.float64)  # x, y, th, v, delta
        self._meas = self._state  # what the sensors measure (the state itself if there is no noise)
        self._goal = goal_pose(self.params)
        self._steps = 0
        self._prev_action = np.zeros(2, dtype=np.float64)
        self._trail: list[tuple[float, float]] = []
        self._min_row_dist = math.inf
        self._gear = 1  # +1 forward, -1 reverse
        self._gear_timer = 0.0
        self._n_switches = 0

    # ------------------------------------------------------------------ API
    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            # separate RNGs for held-out dynamics and sensors: enabling them does not change the scenario or
            # the unmodelled dynamics drawn from the seed (scenario-by-scenario comparisons)
            self._rng_res = np.random.default_rng([int(seed), 101])
            self._rng_sensor = np.random.default_rng([int(seed), 202])
            self._rng_gps = np.random.default_rng([int(seed), 303])
            self._rng_ter = np.random.default_rng([int(seed), 404])
        opts = options or {}

        # Allows forcing specific params (useful in evaluation)
        lib_start, no_guide_path = None, False
        if "params" in opts and isinstance(opts["params"], EpisodeParams):
            self.params = opts["params"]
            # the reference is only valid for its own scenario (not in the evaluation)
            own = self.params.vehicle == self.fixed_vehicle and self.params.crop == self.fixed_crop
            self._set_reference(self._fixed_ref if own and self._library is None else None)
        elif self._library is not None:
            if "scenario" in opts:  # specific library scenario (validation during training)
                self._scenario_idx = int(opts["scenario"])
            else:
                self._scenario_idx = int(self._lib_pool[self._rng.integers(len(self._lib_pool))])
            self.params, lib_start, ref = self._library.get(self._scenario_idx)
            ref = self._library_ref(self._scenario_idx, ref)
            # scenario with no known manoeuvre (experiment 28): no guide path, hence no progress reward and
            # no mid-manoeuvre start
            no_guide_path = ref is None or len(ref) < 2
            self._set_reference(None if no_guide_path else ref)
        else:
            self.params = sample_episode_params(
                self.dr_mode, self._rng,
                self.fixed_vehicle, self.fixed_crop, self.ranges,
            )
            if self._ref_override is not self._fixed_ref:
                self._set_reference(self._fixed_ref)

        s0 = start_pose(self.params)
        if lib_start is not None and "start" not in opts:
            # library start: already includes its noise and is where the reference begins
            opts = {**opts, "start": lib_start}
        rand_geom = self.dr_mode in (DRMode.GEOMETRY, DRMode.JOINT)
        if "start" in opts:
            # fixed start pose (evaluation: all policies start identically)
            s0 = np.asarray(opts["start"], dtype=np.float64)
        elif rand_geom and not self._curr_on:
            s0 = s0 + np.array(
                [
                    self._rng.normal(0, self.init_noise.x_std),
                    self._rng.normal(0, self.init_noise.y_std),
                    math.radians(
                        self._rng.normal(0, self.init_noise.theta_std_deg)
                    ),
                ]
            )
        self._goal = goal_pose(self.params)
        self._ref_idx = 0
        self._gear = 1
        # does the episode start at the backplay frontier (u == u_min)? Used by
        # the adaptive curriculum to measure success only where it is learning
        self._at_frontier = not self._curr_on
        if self._curr_on and no_guide_path:
            self._at_frontier = True  # always from the start
        elif self._curr_on:
            if self._rng.random() < self._frontier_p:
                u = self._u_min
                self._at_frontier = True
            else:
                u = float(self._rng.uniform(self._u_min, self._u_max))
            if u > 1e-6:
                s0 = self._backplay_pose(s0, u)
        self._state = np.array([s0[0], s0[1], s0[2], 0.0, 0.0], dtype=np.float64)
        self._prev_dpos, self._prev_dtheta = pose_errors(self._state[:3], self._goal)
        self._zone_given = False
        self._rev_steps = 0  # steps in reverse (metric 11: segments)
        self._gear_timer = 0.0
        # the episode starts stopped: any gear can be engaged without waiting
        self._time_in_gear = self.min_gear_time
        self._n_switches = 0  # gear changes (metric 11: segments)
        self._steps = 0
        self._prev_action = np.zeros(2)
        self._delta_cmd = 0.0  # the wheels start straight
        self._trail = [(float(s0[0]), float(s0[1]))]
        self._min_row_dist = math.inf

        # episode's unmodelled dynamics: option > sampling by level > fixed > none
        if "unmodeled" in opts:
            self.unmodeled = opts["unmodeled"] or UnmodeledDynamics()
        elif self.unmodeled_level > 0:
            self.unmodeled = sample_unmodeled(self._rng, self.unmodeled_level)
        else:
            self.unmodeled = self._unmodeled_fixed or UnmodeledDynamics()
        self._cmd_queue = deque([(0.0, 0.0)] * int(self.unmodeled.delay_steps))
        self._bl_delta = 0.0

        # robustness evaluation: left turn, held-out dynamics and sensor noise for the episode
        self.mirror = bool(opts.get("mirror", False))
        if "held_out" in opts:
            self.held_out = opts["held_out"] or ReservedDynamics()
        elif self.held_out_level > 0:
            self.held_out = sample_reserved(self._rng_res, self.held_out_level)
        else:
            self.held_out = self._held_out_fixed or ReservedDynamics()
        if self.mirror:
            # the mirrored world is simulated: signed effects switch sides
            self.held_out = self.held_out.mirrored()
        self._res_on = self.held_out.active()
        if "sensor" in opts:
            self.sensor = opts["sensor"] or SensorNoise()
        elif self.sensor_range is not None:
            self.sensor = NOMINAL_SENSOR.scaled(float(self._rng_sensor.uniform(*self.sensor_range)))
        elif self.sensor_level > 0:
            self.sensor = NOMINAL_SENSOR.scaled(self.sensor_level)
        else:
            self.sensor = self._sensor_fixed or SensorNoise()
        if "gps" in opts:
            self.gps = opts["gps"] or GpsError()
        elif self.gps_level > 0:
            self.gps = NOMINAL_GPS.scaled(self.gps_level)
        else:
            self.gps = self._gps_fixed or GpsError()
        self._gps_on = self.gps.active()
        if self._gps_on:
            # the bias starts in its stationary distribution; no ongoing jump and no stored poses
            self._gps_bias = self.gps.bias_std * self._rng_gps.normal(size=2)
            self._gps_jump, self._gps_jump_left = np.zeros(2), 0
            self._gps_poses: deque = deque()
        if self.physics_name == "mujoco":
            from .mujoco_physics import MuJoCoPhysics, sample_terrain

            level = self.terrain_level if self.terrain_range is None else float(self._rng_ter.uniform(*self.terrain_range))
            self.terrain = opts.get("terrain") or sample_terrain(self._rng_ter, level, self.terrain_family)
            self._physics = MuJoCoPhysics(self.params.vehicle, self.terrain, self.dt, opts.get("mujoco_scene", ""),
                                        self.held_out if self._res_on else None)
            self._physics.reset(self._state)
        self._measure()

        obs = self._get_obs()
        # vars() rather than asdict(): the fields are scalars and asdict deep-copies
        # at each reset (expensive with the 1-step backplay episodes)
        info = {"params": vars(self.params.vehicle) | vars(self.params.crop)}
        if self.unmodeled.active():
            info["unmodeled"] = self.unmodeled.as_dict()
        if self._res_on:
            info["held_out"] = self.held_out.as_dict()
        if self.mirror:
            info["mirror"] = True
        if self._physics is not None:
            info["terrain"] = self.terrain.as_dict()
        return obs, info

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64).reshape(-1)
        assert action.shape == (2,), f"expected action of shape (2,), got {action.shape}"

        v_cmd, delta_cmd = self._command(action)
        n_switches_before = self._n_switches
        # what it returns is the command that actually reaches the actuators (after the delay and dead zone)
        v_cmd, delta_cmd = self._move(v_cmd, delta_cmd)
        x, y, th, v, delta = self._state
        self._steps += 1
        if v < -0.05:
            self._rev_steps += 1
        self._trail.append((x, y))
        self._measure()
        return self._close_step(v_cmd, delta_cmd, n_switches_before)

    def _command(self, action: np.ndarray) -> tuple[float, float]:
        """Physical command (v_cmd, delta_cmd) for an action, clipped to the episode limits."""
        v_lim = self.params.vehicle.v_max
        if self._v_cap is not None:
            v_lim = min(v_lim, self._v_cap)
        v_rev = self.params.vehicle.v_rev_max
        v_cmd = float(np.clip(action[0], -v_rev, v_lim))
        d_lim = self.params.vehicle.delta_max
        if self.steer_rate > 0:
            frac = float(np.clip(action[1] / math.radians(DEFAULT_DELTA_ABS_DEG), -1.0, 1.0))
            self._delta_cmd = float(np.clip(self._delta_cmd + frac * self.steer_rate * self.dt, -d_lim, d_lim))
            delta_cmd = self._delta_cmd
        else:
            delta_cmd = float(np.clip(action[1], -d_lim, d_lim))
        return v_cmd, delta_cmd

    def _move(self, v_cmd: float, delta_cmd: float) -> tuple[float, float]:
        """Advances the vehicle dynamics one step with the given physical command (no reward or episode
        termination). Returns the command that reaches the actuators, after the delay and dead zone."""
        v_rev = self.params.vehicle.v_rev_max
        d_lim = self.params.vehicle.delta_max
        rs = self.held_out

        # Unmodelled dynamics on the command: delay and throttle dead zone
        un = self.unmodeled
        if un.delay_steps > 0:
            self._cmd_queue.append((v_cmd, delta_cmd))
            v_cmd, delta_cmd = self._cmd_queue.popleft()
        if un.deadband_mps > 0 and abs(v_cmd) < un.deadband_mps:
            v_cmd = 0.0

        # Gear change: if the command asks for the direction opposite to the
        # engaged gear, the vehicle brakes to a stop and waits gear_switch_time
        # before engaging the new one (on the Twizy the gear is changed over CAN
        # by emulating the buttons). Meanwhile the speed set-point is 0.
        x, y, th, v, delta = self._state
        want = 1 if v_cmd > V_DEADBAND else (-1 if v_cmd < -V_DEADBAND else 0)
        v_target = v_cmd
        if want != 0 and want != self._gear:
            v_target = 0.0
            if abs(v) < V_STOP and self._time_in_gear >= self.min_gear_time - 1e-9:
                self._gear_timer += self.dt
                if self._gear_timer >= self._gear_time() - 1e-9:
                    self._gear = want
                    self._gear_timer = 0.0
                    self._time_in_gear = 0.0
                    self._n_switches += 1
        else:
            self._gear_timer = 0.0
        self._time_in_gear += self.dt

        if self._physics is not None:
            # alternative physics (experiment 20): the low-level loops follow the command with their time constants
            # and MuJoCo provides the rest (wheels, grip, mass, slope). The bicycle model's unmodelled dynamics
            # (slip, understeer, backlash) are not applied: here they come from the physics. Of the held-out
            # dynamics (experiment 34) only the actuator effects apply: here, the steering limit reduced on one side
            vp = self.params.vehicle
            lo, hi = -d_lim, d_lim
            if self._res_on:
                lo, hi = -d_lim * (1.0 + min(rs.steer_asym, 0.0)), d_lim * (1.0 - max(rs.steer_asym, 0.0))
            self._state = self._physics.move(float(np.clip(v_target, -v_rev, vp.v_max)),
                                             float(np.clip(delta_cmd, lo, hi)), vp.tau_v, vp.tau_delta)
            self._state[2] = wrap_angle(self._state[2])
            return v_cmd, delta_cmd

        # First-order dynamics, exact discretisation with the command held constant
        # over dt (stable for any dt/tau, unlike Euler)
        a_v = 1.0 - math.exp(-self.dt / max(self.params.vehicle.tau_v, 1e-6))
        # slower steering at speed (unmodelled); with lag_speed_gain=0 it is tau_delta
        tau_d = self.params.vehicle.tau_delta * (1.0 + un.lag_speed_gain * abs(v) / self.params.vehicle.v_max)
        a_d = 1.0 - math.exp(-self.dt / max(tau_d, 1e-6))
        # slope towards +y: only while there is a set-point (when stopped, the loop holds position)
        if un.slope_bias_mps > 0 and v_target != 0.0:
            v_target = v_target - un.slope_bias_mps * math.sin(th)
        v = v + (v_target - v) * a_v
        delta_prev = delta
        delta = delta + (delta_cmd - delta) * a_d
        if self._res_on:
            # held-out: the actuator does not turn faster than its limit, and one end stop may be shorter
            if rs.steer_rate_deg_s > 0:
                top = math.radians(rs.steer_rate_deg_s) * self.dt
                delta = min(max(delta, delta_prev - top), delta_prev + top)
            lo = -d_lim * (1.0 + min(rs.steer_asym, 0.0))
            hi = d_lim * (1.0 - max(rs.steer_asym, 0.0))
            delta = float(np.clip(delta, lo, hi))
        else:
            delta = float(np.clip(delta, -d_lim, d_lim))
        v = float(np.clip(v, -v_rev, self.params.vehicle.v_max))

        # steering backlash: the wheels only follow the actuator outside the band
        delta_eff = delta
        if un.backlash_deg > 0:
            b = math.radians(un.backlash_deg)
            if delta > self._bl_delta + b:
                self._bl_delta = delta - b
            elif delta < self._bl_delta - b:
                self._bl_delta = delta + b
            delta_eff = self._bl_delta
        # slip and understeer: what the wheels indicate (observed) is not how far it moves
        v_disp = v * (1.0 - un.slip_long)
        if self._res_on:
            # held-out: misaligned wheels and actual advance different from what the wheels indicate
            delta_eff = delta_eff + math.radians(rs.steer_offset_deg)
            v_disp = v_disp * (1.0 + rs.speed_gain)

        L = self.params.vehicle.L
        x = x + v_disp * math.cos(th) * self.dt
        y = y + v_disp * math.sin(th) * self.dt
        th = th + (v_disp / L) * math.tan(delta_eff) * (1.0 - un.understeer) * self.dt
        if self._res_on:
            # held-out: downhill drift and heading jolts, proportional to speed
            k = abs(v) / self.params.vehicle.v_max
            if rs.drift_mps > 0:
                a = math.radians(rs.drift_dir_deg)
                x = x + rs.drift_mps * k * math.cos(a) * self.dt
                y = y + rs.drift_mps * k * math.sin(a) * self.dt
            if rs.yaw_noise_dps > 0:
                th = th + math.radians(rs.yaw_noise_dps) * k * self.dt * float(self._rng_res.normal())
        th = wrap_angle(th)
        self._state = np.array([x, y, th, v, delta])
        return v_cmd, delta_cmd

    def _close_step(self, v_cmd: float, delta_cmd: float, n_switches_before: int):
        """Collision, success, reward and info for the step just taken."""
        x, y, th = self._state[:3]

        dpos, dtheta = pose_errors(self._state[:3], self._goal)
        pts = footprint_points(x, y, th, self.params)
        collided, reason = check_footprint_collision(x, y, th, self.params, pts)
        self._min_row_dist = min(
            self._min_row_dist, footprint_min_row_distance(x, y, th, self.params, pts)
        )

        # reaching the tolerance while grazing a row in the same step is not a success
        success = (dpos < self._cur_pos) and (dtheta < self._cur_ang) and not collided
        timeout = self._steps >= self.max_steps
        terminated = bool(success or collided)
        truncated = bool((not terminated) and timeout)

        # Reward v3 (phase 4): EUCLIDEAN progress + terminal terms.
        # With reversing the manoeuvre is a 3-point turn with no detour: the
        # Euclidean term is monotonic and the (forward-only) Dubins potential
        # would penalise reversing. Dubins is kept only as a metric in info.
        d_smooth = float(np.sum((np.array([v_cmd, delta_cmd]) - self._prev_action) ** 2))
        self._prev_action = np.array([v_cmd, delta_cmd])
        # Dubins only as a metric (reward v3 does not use it): at the end of the episode
        dub = self._dubins_to_goal() if (terminated or truncated) else float("nan")
        switched = self._n_switches - n_switches_before
        reward = (
            self.w_ref_progress * self._ref_progress()
            - self.w_gear_switch * switched
            + self.w_progress * (self._prev_dpos - dpos)
            + self.w_angle * (self._prev_dtheta - dtheta) / math.pi
            - self.w_time
            - self.w_smooth * d_smooth
        )
        if self.w_extra_segment and switched:
            surplus = [max(0, n + 1 - self.max_segments) for n in (n_switches_before, self._n_switches)]
            reward -= self.w_extra_segment * (surplus[1] - surplus[0])
        self._prev_dpos, self._prev_dtheta = dpos, dtheta
        if (not self._zone_given) and dpos < self.zone_pos and dtheta < self.zone_ang:
            reward += self.zone_bonus
            self._zone_given = True
        if success:
            reward += self.success_bonus
        if collided:
            # Opportunity cost: the remaining time is charged so that crashing
            # early does not save time penalty (phase 4). A quick success does
            # keep its advantage (it only pays for the time actually used).
            reward += self.collision_penalty - self.w_time * (self.max_steps - self._steps)

        info = {
            "dpos": dpos,
            "dtheta_deg": math.degrees(dtheta),
            "dubins_len": dub,
            "success": success,
            "collided": collided,
            "collision_reason": reason,
            "timeout": timeout,
            "steps": self._steps,
            "min_row_dist": self._min_row_dist,
            "feasibility_margin": feasibility_margin(self.params),
            "likely_infeasible": is_likely_infeasible(self.params),
            "R_min": self.params.vehicle.r_min,
            "x_goal": float(self._goal[0]),
            "rev_steps": self._rev_steps,
            "gear_switches": self._n_switches,
            "ref_idx": self._ref_idx,
            "at_frontier": self._at_frontier,
        }
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------- helpers
    def seed_rng(self, seed: int) -> None:
        """Seeds the environment's randomness (scenarios, start noise, unmodelled dynamics) without resetting it."""
        self._rng = np.random.default_rng(seed)
        self._rng_res = np.random.default_rng([int(seed), 101])
        self._rng_sensor = np.random.default_rng([int(seed), 202])
        self._rng_gps = np.random.default_rng([int(seed), 303])
        self._rng_ter = np.random.default_rng([int(seed), 404])

    def _measure(self) -> None:
        """Updates what the sensors measure (position, heading, speed and steering) after the state changes."""
        s = self.sensor
        if not s.active() and not self._gps_on:
            self._meas = self._state
            return
        x, y, th, v, d = self._state
        if self._gps_on:
            x, y, th = self._pose_gps(x, y, th)
        if not s.active():
            self._meas = np.array([x, y, th, v, d])
            return
        sp, sth, sv, sd = s.as_tuple_si()
        n = self._rng_sensor.normal(size=5)
        self._meas = np.array([x + sp * n[0], y + sp * n[1], wrap_angle(th + sth * n[2]),
                               v + sv * n[3], d + sd * n[4]])

    def _pose_gps(self, x: float, y: float, th: float) -> tuple[float, float, float]:
        """Pose as given by a GNSS with persistent errors (GpsError): delayed, biased and with jumps."""
        g = self.gps
        if g.bias_std > 0:
            a = math.exp(-self.dt / max(g.bias_tau, 1e-6))  # exact Gauss-Markov: same variance at all times
            self._gps_bias = a * self._gps_bias + g.bias_std * math.sqrt(1.0 - a * a) * self._rng_gps.normal(size=2)
        if g.jump_rate > 0 and g.jump_std > 0:
            if self._gps_jump_left > 0:
                self._gps_jump_left -= 1
                if self._gps_jump_left == 0:
                    self._gps_jump = np.zeros(2)
            elif self._rng_gps.random() < g.jump_rate * self.dt:
                self._gps_jump = g.jump_std * self._rng_gps.normal(size=2)
                self._gps_jump_left = max(int(round(g.jump_dur / self.dt)), 1)
        self._gps_poses.append((x, y, th))
        while len(self._gps_poses) > g.delay_steps + 1:
            self._gps_poses.popleft()
        x, y, th = self._gps_poses[0]  # the pose from `delay_steps` steps ago (at the start, the oldest available)
        return x + self._gps_bias[0] + self._gps_jump[0], y + self._gps_bias[1] + self._gps_jump[1], th

    def measured_state(self) -> np.ndarray:
        """(x, y, th, v, delta) as seen by the sensors: the only thing a controller should read."""
        return np.array(self._meas, dtype=np.float64)

    def world_state(self) -> np.ndarray:
        """True state in the world frame: in a left turn (`mirror`), the mirror image of what is simulated."""
        x, y, th, v, d = self._state
        if not self.mirror:
            return np.array([x, y, th, v, d])
        return np.array([-x, y, wrap_angle(math.pi - th), v, -d])

    def continue_into_lane(self, dist: float = 3.0, v_ref: float = 0.5, lookahead: float = 2.0) -> dict:
        """After reaching the goal: can the vehicle continue `dist` metres into the lane without touching anything?

        A simple tracker (pure pursuit along the lane axis, at `v_ref`) takes control with the same dynamics
        and sensors as the episode. It is not tuned to anything: it stands for the row-following controller
        that takes over the vehicle when the manoeuvre ends. The crop is extended as needed so that its far
        end does not count as a collision.
        """
        veh, crop = self.params.vehicle, self.params.crop
        extended_params = EpisodeParams(vehicle=veh, crop=replace(
            crop, crop_depth=max(crop.crop_depth, dist + veh.L + veh.front_overhang + 1.0)))
        xg, yg = float(self._goal[0]), float(self._goal[1])  # yg: lane entrance (0 except with an oblique row end)
        n_max = int((3.0 * dist / v_ref + 2.0 * veh.gear_switch_time + 10.0) / self.dt)
        clearance = math.inf
        for k in range(n_max):
            x, y, th, _, _ = self._meas
            # target point on the lane axis, `lookahead` metres further in
            dx, dy = xg - x, (y - lookahead) - y
            lat = -math.sin(th) * dx + math.cos(th) * dy  # to the vehicle's left, positive
            delta_cmd = math.atan(veh.L * 2.0 * lat / (dx * dx + dy * dy))
            self._move(v_ref, float(np.clip(delta_cmd, -veh.delta_max, veh.delta_max)))
            self._measure()
            x, y, th = self._state[:3]
            pts = footprint_points(x, y, th, extended_params)
            collides, end_reason = check_footprint_collision(x, y, th, extended_params, pts)
            clearance = min(clearance, footprint_min_row_distance(x, y, th, extended_params, pts))
            if collides:
                return {"ok": False, "reason": end_reason, "steps": k + 1, "clearance": clearance, "advance": float(yg - y)}
            if y <= yg - dist:
                return {"ok": True, "reason": "", "steps": k + 1, "clearance": clearance, "advance": float(yg - y)}
        return {"ok": False, "reason": "timeout", "steps": n_max, "clearance": clearance,
                "advance": float(yg - self._state[1])}

    def _get_obs(self) -> np.ndarray:
        x, y, th, v, delta = self._meas
        dx, dy = float(self._goal[0] - x), float(self._goal[1] - y)
        dth = wrap_angle(float(self._goal[2]) - th)
        switch = self._gear_timer / max(self._gear_time(), 1e-6)
        base = np.array(
            [x, y, math.cos(th), math.sin(th), v, delta,
             dx, dy, math.cos(dth), math.sin(dth), float(self._gear), switch],
            dtype=np.float32,
        )
        if self.steer_rate > 0:
            return np.concatenate([self._get_obs_core(base), [self._delta_cmd]]).astype(np.float32)
        return self._get_obs_core(base)

    def _get_obs_core(self, base: np.ndarray) -> np.ndarray:
        if not self.privileged:
            return base
        mu = np.array(self.params.as_privileged_vector(), dtype=np.float32)
        mu_norm = self._normalize_privileged(mu)
        if self.privileged_unmodeled:
            un = self.unmodeled.as_dict()
            mx = MAX_UNMODELED.as_dict()
            mu_norm = np.concatenate([mu_norm, np.array(
                [np.clip(float(un[k]) / mx[k], 0.0, 1.0) for k in mx], dtype=np.float32)])
        return np.concatenate([base, mu_norm]).astype(np.float32)

    def _normalize_privileged(self, mu: np.ndarray) -> np.ndarray:
        """Normalises mu to [0,1] using the training ranges. Outside them it is clipped to the bound
        (decision of 4 November) unless clip_privileged=False."""
        r = self.ranges
        bounds = [
            r.row_spacing, r.headland_width,
            (float(r.n_lanes[0]), float(r.n_lanes[1])),
            r.L, r.delta_max_deg, r.tau_v, r.tau_delta,
        ]
        out = np.zeros_like(mu, dtype=np.float32)
        for i, ((lo, hi), val) in enumerate(zip(bounds, mu)):
            u = (val - lo) / (hi - lo + 1e-9)
            out[i] = float(np.clip(u, 0.0, 1.0)) if self.clip_privileged else float(u)
        return out

    def _library_ref(self, i: int, ref: np.ndarray | None) -> np.ndarray | None:
        """Guide path for scenario i: its plan with margin (ref_plans) if it exists; otherwise the library one."""
        if self._ref_planes is None:
            return ref
        poses, offsets = self._ref_planes
        if offsets[i + 1] - offsets[i] > 1:
            return poses[offsets[i]:offsets[i + 1]]
        return ref

    def _set_reference(self, poses: np.ndarray | None) -> None:
        """Planner reference for the episode (backplay and progress)."""
        self._ref_override = None if poses is None else np.asarray(poses, dtype=np.float64)
        self._ref_dir = None  # driving direction (+1/-1) of each reference pose
        self._ref_ds = 0.1
        if self._ref_override is not None and len(self._ref_override) > 1:
            r = self._ref_override
            step = np.diff(r[:, :2], axis=0)
            d = np.sign(step[:, 0] * np.cos(r[:-1, 2]) + step[:, 1] * np.sin(r[:-1, 2]))
            self._ref_dir = np.append(d, d[-1]).astype(int)
            self._ref_ds = float(np.mean(np.hypot(step[:, 0], step[:, 1])))

    def _ref_progress(self) -> float:
        """Advance [m] along the reference since the previous step.

        Searches for the nearest reference pose (position + heading) in a
        window around the current index, so as not to jump between segments
        that overlap (out and back). Progress only counts within `ref_tol` /
        `ref_ang_tol` and when moving in the segment's driving direction:
        otherwise, oscillating back and forth over the overlap would advance
        the index.
        """
        if self._ref_override is None or self.w_ref_progress == 0.0:
            return 0.0
        r = self._ref_override
        lo, hi = max(self._ref_idx - 10, 0), min(self._ref_idx + 30, len(r))
        x, y, th = self._state[:3]
        dxy = np.hypot(r[lo:hi, 0] - x, r[lo:hi, 1] - y)
        dth = np.abs((r[lo:hi, 2] - th + np.pi) % (2 * np.pi) - np.pi)
        j = int(np.argmin(dxy + 1.0 * dth))
        if dxy[j] > self.ref_tol or dth[j] > self.ref_ang_tol:
            return 0.0
        new_idx = lo + j
        v = self._state[3]
        if abs(v) > V_STOP and np.sign(v) != self._ref_dir[min(new_idx, self._ref_idx)]:
            return 0.0
        prog = (new_idx - self._ref_idx) * self._ref_ds
        self._ref_idx = new_idx
        return prog

    def _gear_time(self) -> float:
        return self.params.vehicle.gear_switch_time * self._gear_scale

    def _dubins_to_goal(self) -> float:
        """Dubins length from the current state to the goal (v2 potential)."""
        x, y, th = self._state[:3]
        gx, gy, gth = self._goal
        return dubins_path_length(x, y, th, gx, gy, float(gth),
                                  self.params.vehicle.r_min)

    def get_params(self) -> EpisodeParams:
        return self.params

    def set_curriculum(self, frac: float, frac_phys: float | None = None) -> None:
        """Training curriculum (phase 4): backplay + physical conditions.

        `frac` moves the backplay frontier (u_min = 1 - frac). `frac_phys`
        tightens tolerances, speed cap and gear-change time (0 ->
        curr_pos_0/curr_ang_0/speed_0/instant gear change, 1 -> real values);
        by default it is tied to `frac`. With 1.0 training always happens under
        the evaluation conditions: if they are coupled and backplay stalls, the
        physics never reaches the real one and what is learned does not
        transfer. Called from the callback on the rollout environment;
        evaluation always uses the strict values.
        """
        f = float(min(max(frac, 0.0), 1.0))
        fp = f if frac_phys is None else float(min(max(frac_phys, 0.0), 1.0))
        self._curr_on = True
        self._u_min = 1.0 - f
        self._u_max = 1.0
        f = fp
        self._cur_pos = self._pos_tol_strict + (self._curr_pos_0 - self._pos_tol_strict) * (1.0 - f)
        self._cur_ang = self._ang_tol_strict + (self._curr_ang_0 - self._ang_tol_strict) * (1.0 - f)
        self._v_cap = self._speed_0 + (self._speed_1 - self._speed_0) * f
        self._gear_scale = f

    def _backplay_pose(self, s0_nominal: np.ndarray, u: float) -> np.ndarray:
        """Spawn pose at fraction `u` of the reference arc length.

        Uses the expert reference if one was given (`reference_poses`) or the
        Dubins one otherwise. If the point is in collision, it advances towards
        the goal until a free pose is found (full footprint).
        """
        if self._ref_override is not None:
            poses = self._ref_override
        else:
            gx, gy, gth = self._goal
            poses = dubins_reference_poses(
                float(s0_nominal[0]), float(s0_nominal[1]), float(s0_nominal[2]),
                float(gx), float(gy), float(gth),
                self.params.vehicle.r_min, ds=0.1,
            )
        idx = min(int(u * (len(poses) - 1)), len(poses) - 1)
        while idx < len(poses) - 1:
            x, y, th = poses[idx]
            collided, _ = check_footprint_collision(x, y, th, self.params)
            if not collided:
                break
            idx += 1
        x, y, th = poses[idx]
        if self._ref_override is not None:
            # the vehicle spawns already in the gear of its current segment
            self._ref_idx = idx
            self._gear = int(self._ref_dir[idx])
        return np.array([x, y, th], dtype=np.float64)

    def set_speed_cap(self, v: float) -> None:
        self._v_cap = float(v)

    def get_goal(self) -> np.ndarray:
        return self._goal.copy()

    # ------------------------------------------------------------- render
    def render(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        crop = self.params.crop
        x_goal = float(self._goal[0])
        H = crop.headland_width
        fig, ax = plt.subplots(figsize=(7, 5))
        # Headland
        ax.add_patch(
            plt.Rectangle((-crop.x_margin, 0), x_goal + 2 * crop.x_margin, H,
                          color="#f5f0dd", alpha=0.6, label="headland")
        )
        # Vine rows (zone y<0): green lines at corridor edges
        xs = np.arange(-1, crop.n_lanes + 2) * crop.row_spacing
        for xc in xs:
            for edge in (-crop.row_width / 2, crop.row_width / 2):
                ax.plot([xc + edge - crop.row_spacing / 2] * 2,
                        [-crop.crop_depth, 0], color="green", lw=2, alpha=0.7)
        # Start / goal
        s0 = start_pose(self.params)
        ax.plot(s0[0], s0[1], "bo", label="start")
        ax.plot(self._goal[0], self._goal[1], "r*", ms=12, label="goal")
        # Trajectory
        if len(self._trail) > 1:
            tr = np.array(self._trail)
            ax.plot(tr[:, 0], tr[:, 1], "b-", lw=1.5)
        x, y, th = self._state[:3]
        fp = footprint_points(x, y, th, self.params, ds=0.5)
        ax.fill(fp[:, 0], fp[:, 1], color="blue", alpha=0.25)
        ax.arrow(x, y, 0.4 * math.cos(th), 0.4 * math.sin(th),
                 head_width=0.15, color="blue")
        ax.set_aspect("equal")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_title(
            f"HeadlandTurn ({self.dr_mode.value}"
            f"{', privileged' if self.privileged else ''}) "
            f"H={H:.1f}m d={crop.n_lanes}x{crop.row_spacing:.2f}m"
        )
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        return buf
