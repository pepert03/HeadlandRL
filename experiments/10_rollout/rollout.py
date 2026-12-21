"""Rollout: F_pert imagines before acting (experiment 10).

Every `every` steps, the internal simulator starts from the vehicle's current state and imagines, until the end
of the manoeuvre (or `horizon` steps), what would happen with each candidate. The simulator uses the vineyard
map and the vehicle estimated by the student, without unmodelled dynamics. The candidates are:
  - the E_pert policies of the pool, its own first, each with the student's estimate;
  - (noise=N) its own with N command perturbations over `window` steps;
  - (stop=1) braking and staying stopped.
It drives with the best one until the next decision. Order of preference: success > time-out > collision.
Among successes the one with the most clearance to the limits wins; among time-outs, the one that ends closest;
among collisions, the one that collides latest. The current one is kept if it is not worse than the best by more
than `hysteresis`. This is Bertsekas's rollout with several base policies: with an exact model it is never worse
than the best of them alone (cost improvement property).

With oracle=1, the simulator uses the true vehicle and the policies receive the true parameters (E_pert).
It serves as a ceiling: level 0 = exact model. `model` changes only the internal simulator (the policies still
receive what `oracle` says): 'student' (estimated), 'real' (true vehicle) or 'real_unmodelled' (true vehicle and its
unmodelled dynamics). This separates which part of the ceiling comes from imagining with the right vehicle.
With model='filt', the simulator's vehicle is identified while driving by a particle filter
(identifier.py): it imagines with the most probable one and, with hypotheses=M, also with M posterior samples.
With recup=1, when the best option would be to stop, recovery manoeuvres are also imagined: a fixed command
(speed and steering) for a few steps followed by one of the `recovery_k` best-scored policies.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0 --workers 16 \
      --model "rollout:runs/F_pert/seed_0/student_best.pt:pool=all:every=5" --outdir runs/rollout/all/seed_0/nivel_0
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from simulator import COLLISION, D_ABS, SUCCESS, ALIVE, Actors, BatchSim  # noqa: E402

VEH_ROWS = ("L", "delta_max", "tau_v", "tau_delta")  # each hypothesis's own vehicle (filter)
# recovery manoeuvres: normalised (speed, steering), constant for T steps
MANOEUVRES = [(v, d, T) for v in (-1.0, 1.0) for d in (-1.0, 0.0, 1.0) for T in (10, 20, 30)]
MANOEUVRE_SETS = {"all": MANOEUVRES,  # 18: forwards or backwards, steering to one side, straight or the other, 1, 2 or 3 s
             "reverse": [m for m in MANOEUVRES if m[0] < 0],  # 9: reversing only
             "reverse23": [m for m in MANOEUVRES if m[0] < 0 and m[2] >= 20]}  # 6: reversing for 2 or 3 s
# at the start (begin=1): drive forwards with the steering towards the side opposite to the goal for 1.5, 2.5 or
# 3.5 s and then continue with a policy. It is the swing-out of a "bulb" turn, which no policy does on its own.
SWING_OUT = [(1.0, 1.0, T) for T in (15, 25, 35)]

from headland_rl.adaptation import BASE_DIM, PRIV_DIM, load_student  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled  # noqa: E402


def pool(student_path: str, which: str, subset: str | None = None, extra: str | None = None) -> list[str]:
    """Paths of the pool policies (pool = teachers), the student's first: 'own' (own), 'all' (all) or
    '0,3,5' (seeds of the student's oracle), optionally followed by '+<condition>' to add its 10 seeds
    (e.g. 'all+E_pert_arma+E_pert_extended'; same observation and same network as E_pert).
    extra: individual policies (.zip, separated by '+') added at the end (e.g. the distilled 64 network).
    subset: 's<seed>n<size>', a random subset of the pool (its own and size - 1 of the others), to
    measure how much the result depends on which policies are in it."""
    own = torch.load(student_path, map_location="cpu", weights_only=False)["meta"]["teacher"]
    pieces = which.split("+")
    if pieces[0] == "own":
        seeds = []
    else:
        seeds = range(10) if pieces[0] == "all" else [int(k) for k in pieces[0].split(",")]
    others = [re.sub(r"seed_\d+", f"seed_{k}", own) for k in seeds]
    out = [own] + [p for p in others if p != own]
    for cond in pieces[1:]:
        out += [re.sub(r"runs/[^/]+/seed_\d+", f"runs/{cond}/seed_{k}", own) for k in range(10)]
    if extra:
        out += extra.split("+")
    if subset:
        m = re.fullmatch(r"s(\d+)n(\d+)", subset)
        rest = out[1:]
        idx = np.random.default_rng(int(m[1])).choice(len(rest), size=int(m[2]) - 1, replace=False)
        out = [out[0]] + [rest[i] for i in sorted(idx)]
    return out


class RolloutPolicy:
    def __init__(self, env, student_path: str, which: str = "own", every: int = 5, oracle: int = 0,
                 stop_now: bool = True, noise: int = 0, sigma: float = 0.3, window: int = 20, horizon: int = 300,
                 hysteresis: float = 0.05, noise_base: str = "own", hypothesis_set: int = 0, hyp_level: float = 0.5,
                 filt: int = 0, model: str | None = None, mu_policy: str = "student", particles: int = 512,
                 recovery: int = 0, recovery_k: int = 8, recovery_every: int = 1, manoeuvres: str = "all",
                 sens: float = 0.0, mu_clip: int = 0, subset: str | None = None, extra: str | None = None,
                 lat: str | None = None,
                 own_policy: str | None = None, lazy: float = 0.0, cautious: int = 0, segments: int = 0,
                 w_switch: float = 0.0, begin: int = 0, residual: int = 0, ceiling: int = 0, res_samples: int = 0,
                 base: str | None = None, gps_pos: float = 0.0, gps_ret: float = 0.0, quorum: int = 0,
                 quorum_stopped: int = 0, feasibility: str | None = None, pos_uq: float = 0.0, pos_q: int = 4,
                 pos_uv: float = 0.0, base_cin: int = 1):
        """oracle: 0 = vehicle estimated by the student; 1 = true vehicle; 2 = true vehicle and also its
        unmodelled dynamics (exact internal model). noise_base: policy that is perturbed ('own' = own, or
        'actual' = current). hypotheses: besides the nominal vehicle, M vehicles with unmodelled dynamics sampled
        (level `hyp_level`, the training one) in each episode; each candidate is scored with the mean. filt=k:
        with hypotheses, only the k best with the nominal vehicle (plus the current one and stop) are imagined with
        the others; this way large pools fit in the time of one decision. model: vehicle of the internal simulator
        ('student', 'real', 'real_unmodelled' or 'filt'); by default, the one corresponding to `oracle` (0, 1 and 2).
        mu_pol: what the policies receive as the vehicle, the student's estimate or the filter mean.
        recup: recovery manoeuvres (from the `manoeuvres` set in MANOEUVRE_SETS, each followed by the recovery_k
        best-scored policies) when the choice would be to stop; at most once every `recovery_every` decisions
        while still stopped. sens: sensor noise level the filter takes as known (1 = NOMINAL_SENSOR,
        the data sheet; 0 = exact sensors, as before). It is not the episode's real noise, which the
        planner does not know: it is what the filter is told so that it does not confuse noise with vehicle."""
        from stable_baselines3 import PPO

        self.env, self.base = env, env.unwrapped
        self.f = load_student(student_path, True)
        paths = pool(student_path, which, subset, extra)
        self.ppo = [self.f.teacher] + [PPO.load(p, device="cpu") for p in paths[1:]]
        if own_policy:  # the starting policy (candidate 0) is a different one, e.g. the distilled network
            self.ppo[0] = PPO.load(own_policy, device="cpu")
        self.actors = Actors(self.ppo)
        # experiment 26: policies of the latent world model (experiments/21_latent, .pt separated by '+')
        # as candidates at the end of the pool. They receive the same observation as the others (with the filter's
        # vehicle clipped to [0, 1], as in their training) and hold each command for `action_repeat` steps
        self.n_ppo, self.lat, self._lat_a = len(self.ppo), [], None
        if lat:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "21_latent"))
            from tdmpc import Agent

            self.lat = [Agent.load(r) for r in lat.split("+")]
            self.lat_rep = int(self.lat[0].cfg.action_repeat)
        self.every, self.oracle, self.stop_now = int(every), int(oracle), bool(stop_now)
        self.noise, self.sigma, self.window = int(noise), float(sigma), int(window)
        self.horizon, self.hysteresis = int(horizon), float(hysteresis)
        assert noise_base in ("own", "actual")
        self.noise_base, self.hypothesis_set, self.hyp_level = noise_base, int(hypothesis_set), float(hyp_level)
        self.filt = int(filt)
        self.model = model or ("student", "real", "real_unmodelled")[self.oracle]
        assert self.model in ("student", "real", "real_unmodelled", "filt")
        assert mu_policy in ("student", "filt") and (mu_policy == "student" or self.model == "filt")
        self.mu_policy = mu_policy
        # mu_clip=1: the filter's vehicle is clipped to the training ranges before being given to the
        # policies (as is done with the oracle); the internal simulator still uses the unclipped vehicle
        self.mu_clip = bool(int(mu_clip))
        # Options of 17 November (all off by default: the fifth-round planner does not change).
        # lazy=x (lazy): if what is being done still ends well with ALL the imagined vehicles and with at
        #   least x metres of clearance, no other candidate is imagined in that decision.
        # cautious=1 (cautious): each candidate is scored with its worst imagined vehicle, not with the mean.
        # segments=n (segments): a success with more than n segments is worth 0.5 less (still worth more than not
        #   arriving); w_switch: in addition, each gear change subtracts this (tie-break towards shorter manoeuvres).
        # begin=1: at the first decision the SWING_OUT swing-outs are also tried.
        # residual=1: the internal simulator adds what the filter does not explain about the motion, learned
        #   without labels from the prediction error during the episode (VehicleFilter.residual)
        self.residual = bool(int(residual))
        assert not self.residual or self.model == "filt"
        # ceiling=1 (ceiling, experiment 16): it imagines with the TRUE vehicle and all its dynamics (unmodelled and
        #   held-out), without learned correction. Measures how much the planner would gain with a perfect internal
        #   model. The filter keeps running and still gives the vehicle to the policies, as always.
        self.ceiling = bool(int(ceiling))
        assert not self.ceiling or self.model == "filt"
        # res_samples=1 (experiment 16): with residual=1, the imagined vehicles (except the first) each carry
        #   a sample of the learned correction instead of its mean: imagining reflects how much is known about it.
        self.res_samples = bool(int(res_samples))
        assert not self.res_samples or ((self.residual or base) and self.hypothesis_set > 0)
        # base=<npz> (experiment 16): the learned correction uses the basis of experiments/16_hybrid_model (the
        #   hand-written functions plus those of a network trained before driving) and also corrects the speed and
        #   steering response. Replaces the one of residual=1.
        # gps_pos=x and gps_ret=x (experiment 16, part D): what the planner is told about the localisation
        #   error, in multiples of NOMINAL_GPS (like `sens` with the sensor noise).
        #   gps_pos: the imagined vehicles (except the first) start from positions shifted by a typical error
        #   (in opposite pairs, new at each decision): a plan that only fits if the position is exact no longer
        #   scores as safe. gps_ret: the measured pose arrives late; it is advanced by that time before imagining.
        from headland_rl.envs.held_out import NOMINAL_GPS

        self.gps_sigma = float(gps_pos) * NOMINAL_GPS.bias_std
        self.gps_ret = int(round(float(gps_ret) * NOMINAL_GPS.delay_steps))
        assert self.gps_sigma == 0 or (self.model == "filt" and self.hypothesis_set > 0)
        # quorum=q (experiment 17): a plan only counts as a success if it ends well with at least q of the imagined
        #   vehicles; otherwise its successes score 0.5, below staying stopped. Currently the mean suffices: a plan
        #   that ends well with 3 of 5 is followed. quorum_stopped=1: only required when deciding while stopped (to
        #   start or restart), not while moving.
        self.quorum, self.quorum_stopped = int(quorum), bool(int(quorum_stopped))
        assert self.quorum <= 1 + self.hypothesis_set
        # feasibility=<npz> (experiment 19): learned model of whether the manoeuvre is feasible, given the map and the
        #   vehicle. At each decision it is averaged over the filter's vehicles. Below pos_uq a quorum of pos_q
        #   imagined vehicles is required (caution only where the manoeuvre looks infeasible); below pos_uv it is
        #   not attempted: it brakes and waits stopped.
        self.pos_uq, self.pos_q, self.pos_uv = float(pos_uq), int(pos_q), float(pos_uv)
        self.feasibility = None
        if feasibility:
            assert self.model == "filt" and (self.pos_uq <= 0 or self.pos_q <= 1 + self.hypothesis_set)
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "19_feasibility"))
            from feasibility import FeasibilityModel

            self.feasibility = FeasibilityModel.load(feasibility)
        self.p_pos = 1.0
        self.base_ap = None
        if base:
            assert self.model == "filt"
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "16_hybrid_model"))
            from basis import Base

            # base_cin=0 (experiment 18): of the learned basis only the actuator part is used (speed
            #   and steering); displacement and rotation are corrected with the hand-written functions, as today
            self.base_ap = Base.load(base, self.base.dt, self.base.fixed_vehicle.v_max, cin=bool(int(base_cin)))
        self.correction = None
        self.lazy, self.cautious = float(lazy), bool(int(cautious))
        self.segments, self.w_switch, self.begin = int(segments), float(w_switch), bool(int(begin))
        self.recovery, self.recovery_k, self.recovery_every = int(recovery), int(recovery_k), max(int(recovery_every), 1)
        self.manoeuvres = MANOEUVRE_SETS[manoeuvres]
        self.pf = None
        if self.model == "filt":
            from identifier import VehicleFilter

            b = self.base
            from headland_rl.envs.held_out import NOMINAL_SENSOR

            self.pf = VehicleFilter(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=particles,
                                     noise=NOMINAL_SENSOR.scaled(float(sens)).as_tuple_si() if sens else None)
        self.extra: dict = {}  # columns of episodes.csv (evaluate_regimes.run_episode)

    # ------------------------------------------------------------------ estimate and internal model
    def _mu(self, obs: np.ndarray) -> np.ndarray:
        """Normalised parameters the policies receive: the true ones (oracle) or the student's estimate
        with the map geometry."""
        obs = np.asarray(obs, np.float32)
        if self.oracle:
            return obs[BASE_DIM:BASE_DIM + PRIV_DIM].copy()
        mu = self.f.estimate(obs[None])[0].astype(np.float32)
        self.mu_student = mu.copy()
        if self.mu_policy == "filt":
            m = self.pf.vehicle_mean()
            mu[3:7] = np.clip(m, 0.0, 1.0) if self.mu_clip else m
        return mu

    def _params(self, mu: np.ndarray) -> EpisodeParams:
        """Internal model: the real map and the true vehicle (model 'real' or 'real_unmodelled') or the estimated one."""
        b = self.base
        crop = CropParams(**vars(b.params.crop))
        if self.model != "student":
            return EpisodeParams(vehicle=b.params.vehicle, crop=crop)
        r, fv = b.ranges, b.fixed_vehicle
        den = [lo + float(m) * (hi - lo) for (lo, hi), m in
               zip([r.L, r.delta_max_deg, r.tau_v, r.tau_delta], mu[3:7])]
        veh = VehicleParams(**{**vars(fv), "L": den[0], "delta_max_deg": den[1], "tau_v": den[2], "tau_delta": den[3]})
        return EpisodeParams(vehicle=veh, crop=crop)

    # ------------------------------------------------------------------ episode
    def _reset(self) -> None:
        b = self.base
        seed = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
        self.rng = np.random.default_rng(seed)
        self.choice = ("pol", 0)
        self.noise_sel: np.ndarray | None = None
        self.policy_noise = 0  # policy to which the chosen perturbation is added
        self.t_plan = 0
        self.n_planes = self.n_changes = 0
        self.steps_other = self.steps_stopped = self.latent_steps = 0
        self.t_plan_s = 0.0
        self.pred_success_0 = -1  # what the first plan predicted for its own policy (1 success, 0 not)
        self.rec_sel = None  # recovery manoeuvre in progress: (v, steering, steps, policy afterwards)
        self.t_rec = 0
        self.n_recovery = self.recovery_steps = 0
        self.n_lazy = self.n_ini = 0  # decisions resolved without imagining alternatives; swing-outs chosen
        self.p_pos, self.n_veto, self.n_cautious = 1.0, 0, 0  # feasibility model: last probability and decisions
        self.correction = None
        self.last_recovery = -10 ** 9  # decision at which recoveries were last imagined
        self.sent_actions: list = []  # last actions sent (they feed the delay in the hypotheses)
        self._annotated_step = -1  # environment step whose action is already in `sent_actions`
        self.prev_step = None  # (state, gear, action) of the previous step, for the filter
        self.mu_student = None
        if self.pf is not None:
            self.pf.rng = np.random.default_rng(seed + 1)
            self.pf.reset()
            # maximum speeds of the episode's vehicle (vehicle spec sheet; they may not be the Twizy's)
            self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max
        # unmodelled-dynamics hypotheses of the episode: the nominal one and M sampled at the training level
        # (with the filter they are renewed at each decision)
        self.hip = None
        if self.model == "real_unmodelled":
            self.hip = [b.unmodeled.as_dict()]
        elif self.hypothesis_set > 0 and self.pf is None:
            self.hip = [UnmodeledDynamics().as_dict()] + [sample_unmodeled(self.rng, self.hyp_level).as_dict()
                                                         for _ in range(self.hypothesis_set)]
        self._extra()

    def _extra(self) -> None:
        b = self.base
        n = b._steps + 1  # steps decided so far, this one included
        self.extra = {"plans": self.n_planes, "changes": self.n_changes,
                      "frac_other": self.steps_other / n, "frac_latent": self.latent_steps / n, "frac_stopped": self.steps_stopped / n,
                      "ms_plan": 1000 * self.t_plan_s / max(self.n_planes, 1), "pred_success_0": self.pred_success_0}
        if self.recovery:
            self.extra["recups"] = self.n_recovery
            self.extra["frac_recovery"] = self.recovery_steps / n
        if self.residual:
            w = self.correction if self.correction is not None else np.zeros(7)
            self.extra["res_advance"], self.extra["res_drift"] = float(w[0]), float(np.hypot(w[2], w[3]))
            self.extra["res_heading"] = float(w[4])
        if self.lazy > 0:
            self.extra["frac_lazy"] = self.n_lazy / max(self.n_planes, 1)
        if self.begin:
            self.extra["swing_out"] = self.n_ini
        if self.feasibility is not None:
            self.extra["p_feasible"] = self.p_pos
            self.extra["frac_veto"] = self.n_veto / max(self.n_planes, 1)
            self.extra["frac_cautious"] = self.n_cautious / max(self.n_planes, 1)
        if self.pf is not None:  # vehicle-estimate error (units of the training range)
            v, un, pf = b.params.vehicle, b.unmodeled, self.pf
            real = (np.array([v.L, v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
            effective = real.copy()  # the filter estimates the effective wheelbase L / (1 - understeer)
            effective[0] = (v.L / (1.0 - un.understeer) - pf.lo[0]) / pf.w[0]
            student = getattr(self, "mu_student", None)
            self.extra["filter_err"] = float(np.abs(pf.vehicle_mean() - effective).mean())
            self.extra["err_student"] = float(np.abs(student[3:7] - real).mean()) if student is not None else np.nan

    def _candidates(self) -> list[tuple[str, int]]:
        c = [("pol", j) for j in range(len(self.ppo) + len(self.lat))]
        c += [("noise", r) for r in range(self.noise)]
        if self.choice[0] in ("noise", "cont") and self.noise_sel is not None:
            c.append(("cont", 0))  # what remains of the previously chosen perturbation
        if self.choice[0] == "recc":
            c.append(("recc", 0))  # what remains of the recovery manoeuvre in progress
        if self.stop_now:
            c.append(("stop", 0))
        return c

    def _simulate(self, mu: np.ndarray, candidates: list, idx: np.ndarray, pert: np.ndarray, hypotheses: list | None,
                 H: int, forced: np.ndarray | None = None, duration: np.ndarray | None = None,
                 return_sim: bool = False) -> tuple:
        """Imagines the candidates (policy `idx`, perturbation `pert` (K, H, 2)) with each unmodelled-dynamics
        hypothesis (None = only the nominal vehicle). `forz` (K, 2) and `dur` (K,): fixed command during the first
        `dur` steps (recovery manoeuvres). Returns the score (K, nh) and whether they end in success (K, nh), and
        with return_sim also the simulator at the end (for tests).
        Score: success (2 + clearance) > time-out or unfinished (0.5-1) > collision (0-0.5)."""
        b = self.base
        sim = BatchSim(self._params(mu), b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.correction = self.correction
        K = len(candidates)
        nh = len(hypotheses) if hypotheses else 1  # batch rows: candidate c, hypothesis h -> c * nh + h
        if hypotheses:
            def row(c):
                return np.tile([float(h[c]) for h in hypotheses], K)

            un = {c: row(c) for c in hypotheses[0] if c not in VEH_ROWS + ("clearance", "res", "wb", "bias")}
            bias = np.tile(np.array([h["bias"] for h in hypotheses]), (K, 1)) if "bias" in hypotheses[0] else None
            if "wb" in hypotheses[0]:  # correction with a learned basis: one set of coefficients per imagined vehicle
                sim.hook = self.base_ap.hook({r: np.tile(np.stack([h["wb"][r] for h in hypotheses]), (K, 1))
                                                 for r in hypotheses[0]["wb"]})
            if "res" in hypotheses[0]:  # one learned correction per imagined vehicle (res_samples=1)
                sim.correction = np.tile(np.array([h["res"] for h in hypotheses]), (K, 1))
            veh = {c: row(c) for c in VEH_ROWS} if VEH_ROWS[0] in hypotheses[0] else None
            hol = row("clearance") if "clearance" in hypotheses[0] else (b._bl_delta if self.model == "real_unmodelled" else None)
            sim.load(K * nh, self._initial_state(hypotheses[0]), b._gear, b._gear_timer, b._time_in_gear, b._steps,
                       b._n_switches, un=un, bias=bias,
                       commands=np.array(self.sent_actions[-3:]) if self.sent_actions else None, clearance=hol, veh=veh,
                       rv=b.held_out.as_dict() if self.ceiling else None, rng_rv=self.rng if self.ceiling else None)
        else:
            sim.load(K, b.measured_state(), b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches)
        idx, pert = np.repeat(idx, nh), np.repeat(pert, nh, axis=0)
        act = self.actors
        es_lat = idx >= self.n_ppo  # rows driven by a latent policy
        has_latent = bool(es_lat.any())
        if has_latent:
            latent_rows = [(j, np.flatnonzero(idx == self.n_ppo + j)) for j in range(len(self.lat))]
            latent_rows = [(j, f) for j, f in latent_rows if len(f)]
            a_lat = np.zeros((len(idx), 2))
            idx = np.where(es_lat, 0, idx)
        W = (act.W1[idx], act.b1[idx], act.W2[idx], act.b2[idx], act.W3[idx], act.b3[idx])
        o = np.empty((K * nh, BASE_DIM + PRIV_DIM))  # observation of the policies: the simulator's plus mu
        o[:, BASE_DIM:] = mu.astype(np.float64)
        stop = np.repeat(np.array([t == "stop" for t, _ in candidates]), nh)
        has_stop = bool(stop.any())
        has_forced = duration is not None and bool(np.any(duration > 0))
        if has_forced:
            forced, duration = np.repeat(forced, nh, axis=0), np.repeat(duration, nh)
        for k in range(H):
            sim.obs(out=o)
            h = np.tanh(np.einsum("ki,kij->kj", o, W[0]) + W[1])
            h = np.tanh(np.einsum("ki,kij->kj", h, W[2]) + W[3])
            a = np.minimum(np.maximum(np.einsum("ki,kij->kj", h, W[4]) + W[5] + pert[:, k], -1.0), 1.0)
            if has_latent:
                if k == 0 or (b._steps + k) % self.lat_rep == 0:
                    for j, f in latent_rows:
                        a_lat[f] = self._latent_command(j, o[f])
                a[es_lat] = np.minimum(np.maximum(a_lat[es_lat] + pert[es_lat, k], -1.0), 1.0)
            if has_stop:
                a[stop, 0] = 0.0
                a[stop, 1] = np.minimum(np.maximum(sim.d[stop] / D_ABS, -1.0), 1.0)
            if has_forced:
                m = k < duration
                a[m] = forced[m]
            sim.step(a)
            if (sim.status != ALIVE).all():
                break
        ex, ch = sim.status == SUCCESS, sim.status == COLLISION
        s = 1.0 - 0.5 * np.minimum(sim.dpos(), 20.0) / 20.0
        ok = 2.0 + np.minimum(sim.margin, 0.3)
        if self.segments or self.w_switch:
            too_long = ((sim.nsw + 1) > self.segments) if self.segments else 0
            ok = ok - 0.5 * too_long - self.w_switch * sim.nsw
        s = np.where(ex, ok, s)
        s = np.where(ch, 0.5 * sim.n / H, s)
        if return_sim:
            return s.reshape(K, nh), ex.reshape(K, nh), sim
        return s.reshape(K, nh), ex.reshape(K, nh)

    def _initial_state(self, hyp: dict) -> np.ndarray:
        """State the imagination starts from: the measured one and, if a pose delay has been declared (gps_ret),
        the pose advanced by that time with the measured speed and steering (which do not arrive late)."""
        s = np.array(self.base.measured_state(), float)
        if self.gps_ret > 0:
            t = self.gps_ret * self.base.dt
            s[0] += s[3] * np.cos(s[2]) * t
            s[1] += s[3] * np.sin(s[2]) * t
            s[2] += s[3] / float(hyp["L"]) * np.tan(s[4]) * t
        return s

    def _score_candidates(self, mu: np.ndarray, candidates: list, idx: np.ndarray, pert: np.ndarray, forced: np.ndarray,
                 duration: np.ndarray, H: int, cur: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Final score (K,), score with the first vehicle (K,) and predicted success with the first vehicle (K,)."""
        if self.filt > 0 and self.hip and len(self.hip) > 1 and self.model != "real_unmodelled":
            # two stages: all with the nominal vehicle (self.hip[0]; with the filter, the most probable one); the
            # `filt` best, the current one and stop, also with the other hypotheses. Only those are eligible; their
            # score is the mean over all
            s0, ex = self._simulate(mu, candidates, idx, pert, self.hip[:1] if self.pf is not None else None, H, forced, duration)
            s0 = s0[:, 0]
            items = set(np.argsort(-s0, kind="stable")[:self.filt].tolist())
            items |= {i for i, c in enumerate(candidates) if c[0] == "stop"} | ({cur} if cur is not None else set())
            items = sorted(items)
            s1, ex1 = self._simulate(mu, [candidates[i] for i in items], idx[items], pert[items], self.hip[1:], H,
                                    forced[items], duration[items])
            s = np.full(len(candidates), -np.inf)
            S = self._with_quorum(np.concatenate([s0[items, None], s1], axis=1), np.concatenate([ex[items], ex1], axis=1))
            s[items] = S.min(axis=1) if self.cautious else S.mean(axis=1)
            return s, s0, ex[:, 0]
        S, ex = self._simulate(mu, candidates, idx, pert, self.hip, H, forced, duration)
        s0 = S[:, 0].copy()
        S = self._with_quorum(S, ex)
        return (S.min(axis=1) if self.cautious else S.mean(axis=1)), s0, ex[:, 0]

    def _with_quorum(self, S: np.ndarray, ex: np.ndarray) -> np.ndarray:
        """Scores (K, nh) after requiring the quorum: in plans that end well with some of the imagined vehicles
        but with fewer than `quorum`, each success is downgraded to 0.5."""
        q = self.quorum
        if self.feasibility is not None and self.p_pos < self.pos_uq:
            q = max(q, self.pos_q)  # the manoeuvre looks infeasible: more agreement is required
        if q <= 0 or ex.shape[1] < 2:
            return S
        if self.quorum_stopped and q == self.quorum and abs(float(self.base.measured_state()[3])) >= 0.05:
            return S
        partial = ex.any(axis=1) & (ex.sum(axis=1) < min(q, ex.shape[1]))
        return np.where(partial[:, None] & ex, 0.5, S)

    def _with_manoeuvres(self, mu: np.ndarray, candidates: list, s: np.ndarray, s0: np.ndarray, H: int,
                       manoeuvres: list) -> tuple[list, np.ndarray]:
        """Adds to the candidates each manoeuvre (fixed command for a few steps) followed by each of the
        `recovery_k` best-scored policies, already scored."""
        pols = [i for i, c in enumerate(candidates) if c[0] == "pol"]
        top = sorted(pols, key=lambda i: -s0[i])[:self.recovery_k]
        rc = [("rec", (m, candidates[i][1])) for m in manoeuvres for i in top]
        fr = np.array([m[:2] for m, _ in (c[1] for c in rc)])
        dr = np.array([m[2] for m, _ in (c[1] for c in rc)])
        ir = np.array([j for _, j in (c[1] for c in rc)])
        sr, _, _ = self._score_candidates(mu, rc, ir, np.zeros((len(rc), H, 2)), fr, dr, H, None)
        return candidates + rc, np.concatenate([s, sr])

    def _plan(self, obs: np.ndarray) -> None:
        t0 = time.perf_counter()
        b = self.base
        if self.pf is not None:  # identify with what has been seen and renew the imagined vehicles
            self.pf.rejuvenate()
            self.hip = self.pf.hypotheses(1 + self.hypothesis_set)
            if self.residual:
                self.correction = self.pf.residual()
                if self.res_samples:
                    # each imagined vehicle carries its own correction: the first, the usual one; the others,
                    # samples of what is known about it (at the start, from the prior distribution)
                    for h, r in zip(self.hip, self.pf.residual_samples(len(self.hip))):
                        h["res"] = r
            if self.base_ap is not None:
                from basis import REGIMES, filter_residuals, noise_variance

                # like the usual one, it is not used until 20 steps have been seen; the samples, from the start
                seen = filter_residuals(self.pf)
                post = (self.base_ap.posterior(*seen, var_extra=noise_variance(self.pf)) if seen is not None
                        else self.base_ap.posterior(None, None, None))
                W = self.base_ap.samples(post, len(self.hip), self.rng if self.res_samples else None)
                if len(self.pf.acc) < 20:
                    for r in REGIMES:
                        W[r][0 if self.res_samples else slice(None)] = 0.0
                for i, h in enumerate(self.hip):
                    h["wb"] = {r: W[r][i] for r in REGIMES}
                    h.pop("res", None)
                self.correction = None
        if self.gps_sigma > 0 and self.hip:
            # assumed position errors: none for the first vehicle; the others, in opposite pairs
            n = len(self.hip) - 1
            z = self.rng.normal(0.0, self.gps_sigma, ((n + 1) // 2, 2))
            sg = np.concatenate([z, -z])[:n]
            self.hip[0]["bias"] = np.zeros(2)
            for h, s in zip(self.hip[1:], sg):
                h["bias"] = s
        if self.ceiling:
            # exact internal model. The heading jolts are random: if there are any, it is imagined several times
            v = b.params.vehicle
            exact = {"L": v.L, "delta_max": v.delta_max, "tau_v": v.tau_v, "tau_delta": v.tau_delta,
                      **b.unmodeled.as_dict(), "clearance": b._bl_delta}
            self.hip = [exact] * (1 + self.hypothesis_set if b.held_out.yaw_noise_dps > 0 else 1)
            self.correction = None
        if self.feasibility is not None:
            self.p_pos = self.feasibility.prob_filter(b.params.crop, self.pf)
            self.n_cautious += int(self.p_pos < self.pos_uq)
            if self.p_pos < self.pos_uv:
                # the manoeuvre looks infeasible: it is not attempted (if already moving, it brakes and waits)
                if self.n_planes == 0:
                    self.pred_success_0 = 0
                if self.choice != ("stop", 0):
                    self.n_changes += 1
                self.choice = ("stop", 0)
                self.n_veto += 1
                self.n_planes += 1
                self.t_plan_s += time.perf_counter() - t0
                return
        if self.choice[0] == "recc" and b._steps - self.t_rec >= self.rec_sel[2]:
            self.choice = ("pol", self.rec_sel[3])  # the manoeuvre has finished: its policy follows
        mu = self._mu(obs)
        candidates = self._candidates()
        K = len(candidates)
        H = max(min(self.horizon, b.max_steps - b._steps), 1)
        if self.lazy > 0 and self.choice[0] in ("pol", "recc"):
            # lazy planner: only what is being done is imagined, with all the vehicles
            if self.choice[0] == "recc":
                v, d, T, j = self.rec_sel
                f1, d1, i1 = np.array([[v, d]]), np.array([T - (b._steps - self.t_rec)]), np.array([j])
            else:
                f1, d1, i1 = np.zeros((1, 2)), np.zeros(1, int), np.array([self.choice[1]])
            S1, _ = self._simulate(mu, [self.choice], i1, np.zeros((1, H, 2)), self.hip, H, f1, d1)
            # (with the manoeuvre in doubt the shortcut does not apply: it must go through the quorum)
            if S1.min() >= 2.0 + self.lazy and not (self.feasibility is not None and self.p_pos < self.pos_uq):
                if self.n_planes == 0:
                    self.pred_success_0 = 1
                self.n_lazy += 1
                self.n_planes += 1
                self.t_plan_s += time.perf_counter() - t0
                return
        # perturbations: Gaussian noise constant over blocks of 5 steps, only during the window
        pert = np.zeros((K, H, 2))
        forced, duration = np.zeros((K, 2)), np.zeros(K, int)
        new_items = {}
        base_noise = self._current_policy() if self.noise_base == "actual" else 0
        pol_de = {}  # policy to which each perturbation is added (or that follows the manoeuvre)
        for i, (t, _) in enumerate(candidates):
            if t == "noise":
                blo = self.rng.normal(0.0, self.sigma, ((self.window + 4) // 5, 2))
                new_items[i] = np.repeat(blo, 5, axis=0)[:self.window]
                pert[i, :min(self.window, H)] = new_items[i][:H]
                pol_de[i] = base_noise
            elif t == "cont":
                rest = self.noise_sel[b._steps - self.t_plan:]
                new_items[i] = rest
                pert[i, :min(len(rest), H)] = rest[:H]
                pol_de[i] = self.policy_noise
            elif t == "recc":
                v, d, T, j = self.rec_sel
                forced[i], duration[i], pol_de[i] = (v, d), T - (b._steps - self.t_rec), j
        idx = np.array([j if t == "pol" else pol_de.get(i, 0) for i, (t, j) in enumerate(candidates)])
        cur = self._index(candidates, self.choice)
        s, s0, ex0 = self._score_candidates(mu, candidates, idx, pert, forced, duration, H, cur)
        if self.n_planes == 0:
            self.pred_success_0 = int(ex0[0])
        best = int(np.argmax(s))
        sel = cur if (cur is not None and s[cur] >= s[best] - self.hysteresis) else best
        if (self.recovery and candidates[sel][0] == "stop"
                and self.n_planes - self.last_recovery >= self.recovery_every):
            # the best option would be to stop: imagine recovery manoeuvres followed by the best-scored policies
            self.last_recovery = self.n_planes
            candidates, s = self._with_manoeuvres(mu, candidates, s, s0, H, self.manoeuvres)
            best = int(np.argmax(s))
            sel = cur if (cur is not None and s[cur] >= s[best] - self.hysteresis) else best
        swing_out = False
        if self.begin and self.n_planes == 0:
            # first decision: swing out towards the opposite side and then each policy (bulb turn)
            n0 = len(candidates)
            candidates, s = self._with_manoeuvres(mu, candidates, s, s0, H, SWING_OUT)
            best = int(np.argmax(s))
            sel = cur if (cur is not None and s[cur] >= s[best] - self.hysteresis) else best
            swing_out = sel >= n0
        new_item = candidates[sel]
        if new_item[0] in ("noise", "cont"):
            self.noise_sel, self.t_plan, self.policy_noise = new_items[sel], b._steps, pol_de[sel]
            new_item = ("cont", 0)
        elif new_item[0] == "rec":
            m, j = new_item[1]
            self.rec_sel, self.t_rec = (*m, j), b._steps
            if swing_out:
                self.n_ini += 1
            else:
                self.n_recovery += 1
            new_item = ("recc", 0)
        if new_item != self.choice:
            self.n_changes += 1
        self.choice = new_item
        self.n_planes += 1
        self.t_plan_s += time.perf_counter() - t0

    @staticmethod
    def _index(candidates, choice) -> int | None:
        for i, c in enumerate(candidates):
            if c == choice:
                return i
        return None

    def _latent_command(self, j: int, o: np.ndarray) -> np.ndarray:
        """Command (n, 2) of latent policy j for the observations o (n, 19)."""
        import torch

        o = np.array(o, dtype=np.float32)
        o[:, BASE_DIM:] = np.clip(o[:, BASE_DIM:], 0.0, 1.0)
        ag = self.lat[j]
        with torch.no_grad():
            return ag.act_pi(ag.encode(torch.from_numpy(o)), False)[0].numpy().astype(np.float64)

    def _current_policy(self) -> int:
        t, j = self.choice
        if t == "recc":
            return self.rec_sel[3]
        return j if t == "pol" else (self.policy_noise if t == "cont" else 0)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        if self.pf is not None and self.prev_step is not None:
            t0 = time.perf_counter()
            self.pf.observe(*self.prev_step, b.measured_state())
            self.t_plan_s += time.perf_counter() - t0
        if b._steps % self.every == 0:
            self._plan(obs)
        t, j = self.choice
        if t == "stop":
            self.steps_stopped += 1
            a = np.array([0.0, np.clip(b.measured_state()[4] / D_ABS, -1, 1)], np.float32)
        elif t == "recc" and b._steps - self.t_rec < self.rec_sel[2]:
            self.recovery_steps += 1
            a = np.array(self.rec_sel[:2], np.float32)
        else:
            mu = self._mu(obs)
            o = np.concatenate([np.asarray(obs, np.float32)[:BASE_DIM], mu])[None]
            jp = self._current_policy()
            if jp >= self.n_ppo:
                # latent policy: decides every `action_repeat` steps and holds the command in between
                if self._lat_a is None or self._lat_a[0] != jp or b._steps % self.lat_rep == 0:
                    self._lat_a = (jp, self._latent_command(jp - self.n_ppo, o)[0].astype(np.float32))
                a = self._lat_a[1].copy()
                self.latent_steps += 1
            else:
                self._lat_a = None
                a = self.ppo[jp].predict(o, deterministic=True)[0][0]
            if t == "cont":
                k = b._steps - self.t_plan
                if k < len(self.noise_sel):
                    a = np.clip(a + self.noise_sel[k], -1.0, 1.0).astype(np.float32)
            if not (t == "pol" and j == 0):
                self.steps_other += 1
        self.executed(a)
        self._extra()
        return a

    def executed(self, a: np.ndarray) -> None:
        """Records the action actually sent to the vehicle at this step. __call__ records its own; if another
        policy drives (the student, when distilling the planner), it must be called afterwards with the executed
        action, so that the imagined delay and the filter use what the vehicle received."""
        b = self.base
        a = np.clip(np.asarray(a, np.float64).reshape(-1), -1.0, 1.0)
        if self._annotated_step == b._steps and self.sent_actions:
            self.sent_actions[-1] = a
        else:
            self.sent_actions = (self.sent_actions + [a])[-3:]
            self._annotated_step = b._steps
        if self.pf is not None:
            self.prev_step = (b.measured_state(), int(b._gear), self.sent_actions[-1])


def make_policy(env, spec: str) -> RolloutPolicy:
    """spec = '<student .pt>[:pool=own|all|0,3,5][:every=n][:oracle=0|1|2][:stop=0|1][:noise=n]
    [:sigma=x][:window=n][:horizon=n][:hysteresis=x][:noise_base=own|actual][:hypotheses=M][:hyp_level=x]
    [:filt=k][:model=student|real|real_unmodelled|filt][:mu_pol=student|filt][:particles=n][:recup=0|1]
    [:recovery_k=n][:recovery_every=n][:manoeuvres=all|reverse|reverse23][:sens=x][:mu_clip=0|1][:sub=s<seed>n<size>][:extra=<zip>+<zip>][:lat=<pt>+<pt>]
    [:own=<zip>][:lazy=x][:cautious=0|1][:segments=n][:w_switch=x][:begin=0|1][:residual=0|1][:ceiling=0|1][:res_samples=0|1][:base=<npz>]
    [:gps_pos=x][:gps_ret=x][:quorum=q][:quorum_stopped=0|1][:feasibility=<npz>][:pos_uq=x][:pos_q=q][:pos_uv=x]
    [:base_cin=0|1]'."""
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return RolloutPolicy(env, parts[0], which=kw.get("pool", "own"), every=int(kw.get("every", 5)),
                         oracle=int(kw.get("oracle", "0")), stop_now=kw.get("stop", "1") == "1",
                         noise=int(kw.get("noise", 0)), sigma=float(kw.get("sigma", 0.3)),
                         window=int(kw.get("window", 20)), horizon=int(kw.get("horizon", 300)),
                         hysteresis=float(kw.get("hysteresis", 0.05)), noise_base=kw.get("noise_base", "own"),
                         hypothesis_set=int(kw.get("hypotheses", 0)), hyp_level=float(kw.get("hyp_level", 0.5)),
                         filt=int(kw.get("filt", 0)), model=kw.get("model"), mu_policy=kw.get("mu_pol", "student"),
                         particles=int(kw.get("particles", 512)), recovery=int(kw.get("recup", 0)),
                         recovery_k=int(kw.get("recovery_k", 8)), recovery_every=int(kw.get("recovery_every", 1)),
                         manoeuvres=kw.get("manoeuvres", "all"), sens=float(kw.get("sens", 0)),
                         mu_clip=int(kw.get("mu_clip", 0)), subset=kw.get("sub"), extra=kw.get("extra"), lat=kw.get("lat"),
                         own_policy=kw.get("own"), lazy=float(kw.get("lazy", 0)),
                         cautious=int(kw.get("cautious", 0)), segments=int(kw.get("segments", 0)),
                         w_switch=float(kw.get("w_switch", 0)), begin=int(kw.get("begin", 0)),
                         residual=int(kw.get("residual", 0)), ceiling=int(kw.get("ceiling", 0)),
                         res_samples=int(kw.get("res_samples", 0)), base=kw.get("base"),
                         gps_pos=float(kw.get("gps_pos", 0)), gps_ret=float(kw.get("gps_ret", 0)),
                         quorum=int(kw.get("quorum", 0)), quorum_stopped=int(kw.get("quorum_stopped", 0)),
                         feasibility=kw.get("feasibility"), pos_uq=float(kw.get("pos_uq", 0)), pos_q=int(kw.get("pos_q", 4)),
                         pos_uv=float(kw.get("pos_uv", 0)), base_cin=int(kw.get("base_cin", 1)))
