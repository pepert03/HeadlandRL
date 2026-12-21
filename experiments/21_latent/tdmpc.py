"""Latent world model with a value function, in the style of TD-MPC2 (Hansen et al., ICLR 2024), at small scale.

Components: encoder obs -> latent (SimNorm), latent dynamics, reward and value as classification over bins
(two-hot over symlog), episode termination, ensemble of value networks with a slow target copy, and policy.
It is trained without reconstructing the observation (latent consistency + reward + value + termination) and
drives by planning in the latent space with MPPI: a short horizon and, beyond it, the value.

Differences from the published version: smaller sizes (for CPU) and nothing else; see README.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from headland_rl.legacy import remap_config, remap_state_dict

# fixed observation scale: 12 base numbers (x, y, cos, sin, v, delta, dx, dy, cos, sin, gear, switch) and
# the 7 true parameters, which already come in [0, 1]
OBS_SCALE = np.array([5, 5, 1, 1, 1, 0.6, 5, 5, 1, 1, 1, 1] + [1] * 7, dtype=np.float32)

# Memory (experiment 29): what the vehicle did in each previous decision, as seen by the sensors. For each
# simulator step of the decision (up to SUB): forward and lateral displacement in vehicle axes, heading change,
# speed and wheel angle; also the command issued, the gear at the start, the fraction of the steps completed
# and a valid-row flag (padding rows, before the start of the episode, are all zeros).
SUB = 5
TRACE_DIM = 5 * SUB + 5


def trace(states, a, gear: int) -> np.ndarray:
    """Memory row of one decision. `states`: (x, y, th, v, delta) measured before the decision and after
    each simulator step (2 to SUB + 1 rows); `a`: the command in [-1, 1]; `gear`: the gear engaged at the start."""
    e = np.asarray(states, dtype=np.float64)
    f = np.zeros(TRACE_DIM, dtype=np.float32)
    n = min(len(e) - 1, SUB)
    for i in range(n):
        x0, y0, th0 = e[i, :3]
        dx, dy = e[i + 1, 0] - x0, e[i + 1, 1] - y0
        c, s = np.cos(th0), np.sin(th0)
        dth = (e[i + 1, 2] - th0 + np.pi) % (2 * np.pi) - np.pi
        f[5 * i:5 * i + 5] = (10.0 * (c * dx + s * dy), 10.0 * (-s * dx + c * dy), 10.0 * dth, e[i + 1, 3],
                              e[i + 1, 4] / 0.6)
    f[5 * SUB:] = (a[0], a[1], float(gear), n / SUB, 1.0)
    return f


@dataclass
class Cfg:
    obs_dim: int = 19
    act_dim: int = 2
    latent: int = 128
    hidden: int = 128
    simnorm: int = 8
    n_q: int = 3
    bins: int = 101
    vmin: float = -10.0
    vmax: float = 10.0
    horizon: int = 3
    gamma: float = 0.995
    rho: float = 0.5
    lr: float = 3e-4
    enc_lr_scale: float = 0.3
    tau: float = 0.01
    w_cons: float = 20.0
    w_rew: float = 0.1
    w_val: float = 0.1
    w_term: float = 1.0
    entropy_coef: float = 1e-4
    grad_clip: float = 20.0
    batch: int = 256
    # planner
    n_samples: int = 256
    n_pi: int = 16
    n_elite: int = 32
    iters: int = 4
    temp: float = 0.5
    min_std: float = 0.05
    max_std: float = 2.0
    # second batch (README): simulator steps each command is held for, dynamics that predicts the change, and
    # weight of episode ends in the reward and termination losses. By default, the first batch
    action_repeat: int = 1
    residual: bool = False
    w_end: float = 1.0
    # experiment 29: memory. mem = previous decisions seen by the encoder (0 = no memory, the usual behaviour).
    # With memory, the 4 vehicle parameters of the observation are masked (always 0.5) and the encoder receives
    # instead a summary of the last `mem` rows of `trace`. w_aux > 0 adds an output that predicts those 4
    # parameters from the summary (the label is only needed in training)
    mem: int = 0
    mem_hidden: int = 64
    mem_out: int = 32
    w_aux: float = 0.0
    # experiment 30: map. local_map = side, in cells, of the local occupancy map seen by the encoder (0 = no map, the
    # usual behaviour). With a map, the 3 vineyard numbers of the observation are masked (always 0.5) and the
    # encoder receives instead a summary of the map (headland_rl/envs/local_map.py) produced by a small convolutional
    # network. There is no new loss: latent consistency already forces it to predict, without reconstructing
    # anything, the summary of what will be seen after each command
    local_map: int = 0
    map_out: int = 64
    # experiment 39, part E: two of the 4 masked vehicle slots are reused to tell the model how many segments it
    # has driven (segments) and the terrain inclination it measures (incl). They are filled by `fill_slots`
    segments: bool = False
    incl: bool = False


INCL_STD_DEG = 0.3  # inclinometer noise with the nominal sensor noise


def fill_slots(obs, base, segments: bool, incl: bool, rng):
    """Copy of the observation with slots 15 (gear changes made / 10) and 16-17 (terrain pitch and roll in the
    vehicle frame, 0.5 = flat, 1 = 20 degrees). In our own simulator the terrain is flat."""
    o = np.array(obs, dtype=np.float32)
    if segments:
        o[15] = min(base._n_switches, 10) / 10.0
    if incl:
        ter = base.terrain
        slope, downhill = (ter.slope_deg, np.radians(ter.dir_deg)) if ter is not None else (0.0, 0.0)
        th = float(base._state[2])
        sd = INCL_STD_DEG * base.sensor.theta_std_deg / 0.3
        pitch, roll = slope * np.cos(downhill - th), slope * np.sin(downhill - th)
        o[16:18] = np.clip(0.5 + (np.array([pitch, roll]) + sd * rng.normal(size=2)) / 40.0, 0.0, 1.0)
    return o


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


def symexp(x):
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1)


class SimNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        s = x.shape
        return F.softmax(x.view(*s[:-1], -1, self.dim), dim=-1).view(*s)


def mlp(n_in: int, hidden: int, n_out: int, layers: int = 2, ended: nn.Module | None = None) -> nn.Sequential:
    m, d = [], n_in
    for _ in range(layers):
        m += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.Mish()]
        d = hidden
    m.append(nn.Linear(d, n_out))
    if ended is not None:
        m.append(ended)
    return nn.Sequential(*m)


class QEnsemble(nn.Module):
    """E identical value networks evaluated at once: (B, n_in) -> (E, B, n_out)."""

    def __init__(self, E: int, n_in: int, hidden: int, n_out: int):
        super().__init__()
        self.E = E
        dims = [n_in, hidden, hidden, n_out]
        self.w = nn.ParameterList()
        self.b = nn.ParameterList()
        self.g = nn.ParameterList()
        self.s = nn.ParameterList()
        for i in range(3):
            lim = 1.0 / np.sqrt(dims[i])
            self.w.append(nn.Parameter(torch.empty(E, dims[i], dims[i + 1]).uniform_(-lim, lim)))
            self.b.append(nn.Parameter(torch.zeros(E, 1, dims[i + 1])))
            if i < 2:
                self.g.append(nn.Parameter(torch.ones(E, 1, dims[i + 1])))
                self.s.append(nn.Parameter(torch.zeros(E, 1, dims[i + 1])))
        with torch.no_grad():  # the output starts at zero, as in TD-MPC2
            self.w[2].zero_()

    def forward(self, x):
        shape_ = x.shape[:-1]
        x = x.reshape(1, -1, x.shape[-1]).expand(self.E, -1, -1)
        for i in range(3):
            x = torch.baddbmm(self.b[i], x, self.w[i])
            if i < 2:
                x = F.mish(F.layer_norm(x, x.shape[-1:]) * self.g[i] + self.s[i])
        return x.reshape(self.E, *shape_, x.shape[-1])


class ValueScale:
    """Range (5th-95th percentiles) of the values, with a moving average: normalises the value in the policy loss."""

    def __init__(self, tau: float = 0.01):
        self.tau, self.v = tau, None

    def update(self, x: torch.Tensor) -> None:
        q = torch.quantile(x.detach().flatten(), torch.tensor([0.05, 0.95], device=x.device))
        v = float(torch.clamp(q[1] - q[0], min=1.0))
        self.v = v if self.v is None else self.v + self.tau * (v - self.v)

    @property
    def value(self) -> float:
        return 1.0 if self.v is None else self.v


class Agent(nn.Module):
    def __init__(self, cfg: Cfg | None = None):
        super().__init__()
        self.cfg = c = cfg or Cfg()
        za = c.latent + c.act_dim
        extra = (c.map_out if c.local_map else 0) + (c.mem_out if c.mem else 0)
        self.enc = mlp(c.obs_dim + extra, c.hidden, c.latent, ended=SimNorm(c.simnorm))
        if c.local_map:
            assert c.local_map % 8 == 0, "the map side must be a multiple of 8"
            side = c.local_map // 8
            self.vis = nn.Sequential(
                nn.Conv2d(1, 16, 3, 2, 1), nn.Mish(), nn.Conv2d(16, 32, 3, 2, 1), nn.Mish(),
                nn.Conv2d(32, 32, 3, 2, 1), nn.Mish(), nn.Flatten(),
                nn.Linear(32 * side * side, c.map_out), nn.LayerNorm(c.map_out), nn.Tanh())
        if c.mem:
            self.mem_gru = nn.GRU(TRACE_DIM, c.mem_hidden, batch_first=True)
            self.mem_end = nn.Sequential(nn.Linear(c.mem_hidden, c.mem_out), nn.LayerNorm(c.mem_out), nn.Tanh())
            self.aux = mlp(c.mem_out, c.hidden, 4)
        self.norm = SimNorm(c.simnorm)
        self.dyn = mlp(za, c.hidden, c.latent, ended=None if c.residual else SimNorm(c.simnorm))
        if c.residual:  # starts out predicting 'nothing changes'
            with torch.no_grad():
                self.dyn[-1].weight.zero_()
                self.dyn[-1].bias.zero_()
        self.rew = mlp(za, c.hidden, c.bins)
        self.term = mlp(c.latent, c.hidden, 1)
        self.pi = mlp(c.latent, c.hidden, 2 * c.act_dim)
        self.Q = QEnsemble(c.n_q, za, c.hidden, c.bins)
        self.Q_slow = QEnsemble(c.n_q, za, c.hidden, c.bins)
        self.Q_slow.load_state_dict(self.Q.state_dict())
        for p in self.Q_slow.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            self.rew[-1].weight.zero_()
        self.register_buffer("cells", torch.linspace(c.vmin, c.vmax, c.bins))
        self.register_buffer("obs_scale", torch.from_numpy(OBS_SCALE[:c.obs_dim].copy()))
        self.scale = ValueScale()
        self.opt = self.opt_pi = None
        self._mean = None

    # ------------------------------------------------------------------ components
    def memory_summary(self, hist):
        """Summary of the memory: (..., mem, TRACE_DIM) -> (..., mem_out)."""
        shape_ = hist.shape[:-2]
        h = self.mem_gru(hist.reshape(-1, *hist.shape[-2:]))[1][0]
        return self.mem_end(h).reshape(*shape_, -1)

    def memory_summary_seq(self, hist):
        """Summary after each row: (B, n, TRACE_DIM) -> (B, n, mem_out). In training, a single pass gives the memory
        of the starting observation and that of each subsequent step of the sequence."""
        return self.mem_end(self.mem_gru(hist)[0])

    def map_summary(self, local_map):
        """Summary of the local map: (..., side, side) with values from 0 to 255 -> (..., map_out)."""
        shape_ = local_map.shape[:-2]
        g = local_map.reshape(-1, 1, *local_map.shape[-2:]).float() / 255.0
        return self.vis(g).reshape(*shape_, -1)

    def encode(self, obs, hist=None, ctx=None, local_map=None):
        c = self.cfg
        if not (c.mem or c.local_map):
            return self.enc(obs / self.obs_scale)
        o = (obs / self.obs_scale).clone()
        parts = [o]
        if c.local_map:
            o[..., 12:15] = 0.5  # the vineyard is not given as numbers: it has to extract it from the map
            parts.append(self.map_summary(local_map))
        if c.mem:
            # the vehicle is not given: it has to extract it from the memory
            o[..., 18] = 0.5
            if not c.segments:
                o[..., 15] = 0.5
            if not c.incl:
                o[..., 16:18] = 0.5
            parts.append(self.memory_summary(hist) if ctx is None else ctx)
        return self.enc(torch.cat(parts, -1))

    def _map(self, local_map):
        if not self.cfg.local_map:
            return None
        return torch.as_tensor(local_map).view(1, self.cfg.local_map, self.cfg.local_map)

    def _hist(self, hist):
        if not self.cfg.mem:
            return None
        if hist is None:
            return torch.zeros(1, self.cfg.mem, TRACE_DIM)
        return torch.as_tensor(hist, dtype=torch.float32).view(1, self.cfg.mem, TRACE_DIM)

    def next_latent(self, z, a):
        return self._dyn(z, torch.cat([z, a], -1))

    def _dyn(self, z, za):
        if self.cfg.residual:
            # the latent is a group-wise softmax: add the correction to its logarithm and renormalise
            return self.norm(torch.log(z + 1e-6) + self.dyn(za))
        return self.dyn(za)

    def two_hot(self, x):
        c = self.cfg
        x = torch.clamp(symlog(x), c.vmin, c.vmax)
        step = (c.vmax - c.vmin) / (c.bins - 1)
        bin_pos = (x - c.vmin) / step
        i = torch.clamp(torch.floor(bin_pos), max=c.bins - 2).long()
        f = (bin_pos - i).unsqueeze(-1)
        out = torch.zeros(*x.shape, c.bins, device=x.device)
        out.scatter_(-1, i.unsqueeze(-1), 1 - f)
        out.scatter_(-1, (i + 1).unsqueeze(-1), f)
        return out

    def from_logits(self, logits):
        return symexp((F.softmax(logits, -1) * self.cells).sum(-1))

    def reward(self, z, a):
        return self.from_logits(self.rew(torch.cat([z, a], -1)))

    def act_pi(self, z, stochastic: bool = True):
        """Policy command in [-1, 1] and its log-probability."""
        mu, ls = self.pi(z).chunk(2, -1)
        ls = -10.0 + 0.5 * 12.0 * (torch.tanh(ls) + 1)  # log_std in [-10, 2]
        eps = torch.randn_like(mu) if stochastic else torch.zeros_like(mu)
        u = mu + eps * ls.exp()
        a = torch.tanh(u)
        logp = (-0.5 * eps.pow(2) - ls - 0.5 * np.log(2 * np.pi)).sum(-1) - torch.log(1 - a.pow(2) + 1e-6).sum(-1)
        return a, logp

    def value(self, z, a, slow: bool = False, mode: str = "mean"):
        """Scalar value: 'media' (mean) of the ensemble or 'min' of two random networks."""
        q = (self.Q_slow if slow else self.Q)(torch.cat([z, a], -1))
        if mode == "min":
            i = torch.randperm(self.cfg.n_q)[:2]
            return torch.minimum(self.from_logits(q[i[0]]), self.from_logits(q[i[1]]))
        return self.from_logits(q).mean(0)

    # ------------------------------------------------------------------ learning
    def prepare(self) -> None:
        c = self.cfg
        # on GPU, fused Adam in a single operation per step (same arithmetic, fewer calls)
        opt_kw = {"fused": True} if next(self.parameters()).is_cuda else {}
        self.opt = torch.optim.Adam([
            {"params": list(self.enc.parameters()) + (list(self.mem_gru.parameters()) + list(self.mem_end.parameters())
                                                       + list(self.aux.parameters()) if c.mem else [])
             + (list(self.vis.parameters()) if c.local_map else []),
             "lr": c.lr * c.enc_lr_scale},
            {"params": self.dyn.parameters()}, {"params": self.rew.parameters()},
            {"params": self.term.parameters()}, {"params": self.Q.parameters()}], lr=c.lr, **opt_kw)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=c.lr, eps=1e-5, **opt_kw)

    def update(self, o, a, r, o2, ended, val, h=None, g=None, g2=None, world: bool = False,
                   evaluate: bool = False) -> dict:
        """One learning step. o, o2: (H, B, obs); a: (H, B, 2); r, fin, val: (H, B). `val` is 0 at the steps
        beyond the end of the sequence's episode. With memory, h: (B, mem + H, TRACE_DIM) are the `mem` rows before
        o[0] and the H rows of the sequence itself: after row mem - 1 + t is the memory of o[t], and after row
        mem + t, that of o2[t] (which when driving sees at most `mem` rows; here, up to mem + H).
        With a map, g: (B, side, side) is the map of o[0] and g2: (H, B, side, side) those of o2.

        Experiment 34 (fine-tuning with logs): `world=True` learns only the world model (next-latent prediction,
        reward and termination); value and policy are left untouched. Which components change is decided by the
        caller, by disabling gradients on the others. `evaluate=True` returns the losses without learning anything."""
        c = self.cfg
        H = o.shape[0]
        ctxs = self.memory_summary_seq(h) if c.mem else None
        with torch.no_grad():
            z2 = self.encode(o2, ctx=ctxs[:, c.mem:].transpose(0, 1) if c.mem else None, local_map=g2)
            a2, _ = self.act_pi(z2)
            target = r + c.gamma * (1 - ended) * self.value(z2, a2, slow=True, mode="min")
            obj_q = self.two_hot(target)
            obj_r = self.two_hot(r)
        p_aux = torch.zeros((), device=o.device)
        ctx = ctxs[:, c.mem - 1] if c.mem else None
        z = self.encode(o[0], ctx=ctx, local_map=g)
        if c.mem and c.w_aux > 0:
            p_aux = F.mse_loss(torch.sigmoid(self.aux(ctx)), o[0][:, 15:19].clamp(0, 1))
        zs, z_seq = [z], []
        for t in range(H):  # the dynamics are unrolled step by step; the heads, at once over all steps
            z_seq.append(torch.cat([z, a[t]], -1))
            z = self._dyn(z, z_seq[-1])
            zs.append(z)
        z_seq, zp = torch.stack(z_seq), torch.stack(zs[1:])  # (H, B, .)
        weights = (torch.tensor([c.rho ** t for t in range(H)], device=o.device).view(H, 1) * val / val.sum(1, keepdim=True).clamp(min=1.0))
        pf = weights * (1.0 + (c.w_end - 1.0) * ended)  # episode ends (collision or arrival) weigh more
        p_rew = (-(obj_r * F.log_softmax(self.rew(z_seq), -1)).sum(-1) * pf).sum()
        p_val = (-(obj_q * F.log_softmax(self.Q(z_seq), -1)).sum(-1).mean(0) * weights).sum()
        p_cons = (F.mse_loss(zp, z2, reduction="none").mean(-1) * weights).sum()
        p_term = (F.binary_cross_entropy_with_logits(self.term(zp).squeeze(-1), ended, reduction="none") * pf).sum()
        f = lambda x: float(x.detach())  # noqa: E731
        p_world = (c.w_cons * p_cons + c.w_rew * p_rew + c.w_term * p_term) / H
        if evaluate:
            return {"world": f(p_world), "cons": f(p_cons) / H, "rew": f(p_rew) / H, "val": f(p_val) / H,
                    "term": f(p_term) / H}
        total = p_world if world else ((c.w_cons * p_cons + c.w_rew * p_rew + c.w_val * p_val + c.w_term * p_term) / H
                                       + c.w_aux * p_aux)  # without `world`, the usual loss
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            [p for g in self.opt.param_groups for p in g["params"]], c.grad_clip)
        self.opt.step()
        if world:
            return {"total": f(total), "world": f(p_world), "cons": f(p_cons) / H, "rew": f(p_rew) / H,
                    "term": f(p_term) / H, "grad": f(norm)}

        # policy: maximises the (normalised) value plus a little entropy, over the latents already computed
        zd = torch.stack(zs[:H]).detach()
        ap, logp = self.act_pi(zd)
        for p in self.Q.parameters():
            p.requires_grad_(False)
        q = self.value(zd, ap)
        for p in self.Q.parameters():
            p.requires_grad_(True)
        self.scale.update(q[0])
        p_pi = ((c.entropy_coef * logp - q / self.scale.value) * weights).sum() / H
        self.opt_pi.zero_grad(set_to_none=True)
        p_pi.backward()
        torch.nn.utils.clip_grad_norm_(self.pi.parameters(), c.grad_clip)
        self.opt_pi.step()

        with torch.no_grad():
            for pl, p in zip(self.Q_slow.parameters(), self.Q.parameters()):
                pl.lerp_(p, c.tau)
        return {"total": f(total), "world": f(p_world), "cons": f(p_cons) / H, "rew": f(p_rew) / H, "val": f(p_val) / H, "term": f(p_term) / H,
                "pi": f(p_pi), "q": f(q.mean()), "scale": self.scale.value, "grad": f(norm), "aux": f(p_aux)}

    # ------------------------------------------------------------------ driving
    @torch.no_grad()
    def _sequence_value(self, z, actions):
        """Expected return of each command sequence (H, N, 2) from the latent z (N, L)."""
        c = self.cfg
        G = torch.zeros(z.shape[0])
        discount = torch.ones(z.shape[0])
        for t in range(actions.shape[0]):
            G = G + discount * self.reward(z, actions[t])
            z = self.next_latent(z, actions[t])
            alive = (self.term(z).squeeze(-1) < 0).float()  # termination prob. < 0.5
            discount = discount * c.gamma * alive
        a, _ = self.act_pi(z)
        return G + discount * self.value(z, a)

    @torch.no_grad()
    def imagined_value(self, z, a, steps: int):
        """What the model expects to gain by issuing command a (N, 2) from z (N, L) and then following its own
        policy: it imagines `steps` decisions with its dynamics, reward and termination prediction, and closes with
        its value. With steps=0 it is the learned value as is. (Experiment 27.)"""
        c = self.cfg
        G = torch.zeros(z.shape[0])
        discount = torch.ones(z.shape[0])
        for _ in range(steps):
            G = G + discount * self.reward(z, a)
            z = self.next_latent(z, a)
            discount = discount * c.gamma * (self.term(z).squeeze(-1) < 0).float()
            a = self.act_pi(z, False)[0]
        return G + discount * self.value(z, a)

    @torch.no_grad()
    def imagined_termination(self, z, a, steps: int):
        """Whether the model imagines the episode ending within the next `steps` decisions, issuing command a (N, 2)
        from z (N, L) and then following its policy (the same rollout as imagined_value). Returns the decision at
        which it ends (0 = the first; -1 = it does not end) and the imagined reward of that decision: a collision
        subtracts 10 and arriving adds 100, so the sign tells which of the two endings it imagines. (Experiment 33.)"""
        step = torch.full((z.shape[0],), -1, dtype=torch.long)
        r_end = torch.zeros(z.shape[0])
        for t in range(steps):
            r = self.reward(z, a)
            z = self.next_latent(z, a)
            ended = (self.term(z).squeeze(-1) >= 0) & (step < 0)
            step[ended] = t
            r_end[ended] = r[ended]
            a = self.act_pi(z, False)[0]
        return step, r_end

    @torch.no_grad()
    def plan(self, obs: np.ndarray, t0: bool, explore: bool, hist=None, local_map=None) -> np.ndarray:
        """Command in [-1, 1]^2 by planning in the latent space (MPPI). `t0`: first step of the episode. `hist`: the
        memory (mem, TRACE_DIM) if the model uses it. `local_map`: the local map (side, side) if the model uses it."""
        c = self.cfg
        H, N = c.horizon, c.n_samples
        z = self.encode(torch.as_tensor(obs, dtype=torch.float32).view(1, -1), self._hist(hist),
                           local_map=self._map(local_map))
        actions = torch.empty(H, N, c.act_dim)
        if c.n_pi > 0:
            zp = z.repeat(c.n_pi, 1)
            for t in range(H):
                actions[t, :c.n_pi], _ = self.act_pi(zp)
                zp = self.next_latent(zp, actions[t, :c.n_pi])
        z = z.repeat(N, 1)
        mu = torch.zeros(H, c.act_dim)
        if not t0 and self._mean is not None:
            mu[:-1] = self._mean[1:]
        std = torch.full((H, c.act_dim), c.max_std)
        for _ in range(c.iters):
            noise = torch.randn(H, N - c.n_pi, c.act_dim)
            actions[:, c.n_pi:] = (mu.unsqueeze(1) + std.unsqueeze(1) * noise).clamp(-1, 1)
            v = self._sequence_value(z, actions).nan_to_num(0.0)
            idx = torch.topk(v, c.n_elite).indices
            ve, ae = v[idx], actions[:, idx]
            p = torch.exp(c.temp * (ve - ve.max()))
            p = p / p.sum()
            mu = (p.view(1, -1, 1) * ae).sum(1)
            std = ((p.view(1, -1, 1) * (ae - mu.unsqueeze(1)) ** 2).sum(1)).sqrt().clamp(c.min_std, c.max_std)
        self._mean = mu
        a = ae[0, int(torch.multinomial(p, 1))]
        if explore:
            a = a + std[0] * torch.randn(c.act_dim)
        return a.clamp(-1, 1).numpy()

    @torch.no_grad()
    def policy(self, obs: np.ndarray, stochastic: bool = False, hist=None, local_map=None) -> np.ndarray:
        """Command of the policy alone, without planning."""
        z = self.encode(torch.as_tensor(obs, dtype=torch.float32).view(1, -1), self._hist(hist),
                           local_map=self._map(local_map))
        return self.act_pi(z, stochastic)[0][0].numpy()

    @torch.no_grad()
    def estimated_vehicle(self, hist) -> np.ndarray:
        """The 4 vehicle parameters (0-1) that the auxiliary output reads from the memory. For measurement only."""
        return torch.sigmoid(self.aux(self.memory_summary(self._hist(hist))))[0].numpy()

    # ------------------------------------------------------------------ disk
    def weights(self) -> dict:
        # always on CPU: the drivers and the exam load it without a GPU
        return {"cfg": asdict(self.cfg), "model": {k: v.detach().cpu() for k, v in self.state_dict().items()},
                "scale": self.scale.v}

    @staticmethod
    def load(path: str) -> "Agent":
        d = torch.load(path, map_location="cpu", weights_only=False)
        ag = Agent(Cfg(**remap_config(d["cfg"])))  # remap_*: models saved before the translation
        ag.load_state_dict(remap_state_dict(d["model"]))
        ag.scale.v = d.get("scale")
        ag.eval()
        return ag
