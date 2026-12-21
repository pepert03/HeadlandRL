"""Step F: online adaptation (student that imitates oracle E).

Oracle E receives the episode's 7 true parameters (geometry + vehicle).
The student does not: an encoder of the recent history (proprioceptive
observations and actions over the last `history_len` steps) estimates them, and
E's frozen policy acts on the estimate (RMA style, Kumar et al. 2021).

The vehicle dynamics (L, delta_max, tau_v, tau_delta) can be inferred from how it
responds to commands; the vineyard geometry cannot. In the real deployment the
geometry comes from the vineyard's GNSS map, so the student supports two modes:
  geometry_from_map=True  -> spacing, headland and lanes are taken from the map
                              (here, the true values) and only the dynamics are estimated;
  geometry_from_map=False -> all 7 are estimated (fully blind student).

Optional self-supervised objective (jepa_weight > 0), action-conditioned JEPA
style: from the history latent at t and the actions t..t+K-1, predict the history
latent at t+K given by a target encoder (EMA moving average of the encoder, no
gradient). A variance penalty (VICReg) prevents collapse. It needs no labels,
which allows adapting the encoder with real-vehicle data, where the parameters
are unknown.

Two student modes:
  mode="mu"     -> estimates the 7 parameters and passes them to E (steps F, F_jepa);
  mode="latent" -> original RMA: oracle E_lat receives no parameters but a summary
                   z = enc(parameters + unmodelled dynamics) learned end-to-end with
                   PPO (LatentExtractor); the student estimates z directly from the
                   history (and the map geometry), so the policy can use what does
                   not fit in 7 numbers.
"""
from __future__ import annotations

import copy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

BASE_DIM = 12  # proprioceptive observation + goal (see HeadlandTurnEnv._get_obs)
ACT_DIM = 2
ROW_DIM = BASE_DIM + ACT_DIM
PRIV_DIM = 7  # spacing, headland, lanes, L, delta_max, tau_v, tau_delta
GEOM = slice(0, 3)
PRIV_NAMES = ["row_spacing", "headland", "n_lanes", "L", "delta_max", "tau_v", "tau_delta"]


class HistoryObs(gym.Wrapper):
    """Appends the last `length` (base obs, action) pairs to the observation.

    History row k = (base obs at t-length+k, action taken at that step), oldest
    first, with zeros before the start of the episode. The action is the one
    given by the policy (in [-1, 1] if it sits on top of NormalizedActions).
    """

    def __init__(self, env: gym.Env, length: int):
        super().__init__(env)
        self.length = length
        self._hist = np.zeros((length, ROW_DIM), dtype=np.float32)
        self._last = None
        inner = env.observation_space
        n = length * ROW_DIM
        self.observation_space = spaces.Box(
            low=np.concatenate([inner.low, np.full(n, -50.0, np.float32)]),
            high=np.concatenate([inner.high, np.full(n, 50.0, np.float32)]),
            dtype=np.float32,
        )

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        return np.concatenate([obs, self._hist.ravel()]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._hist[:] = 0.0
        self._last = obs
        return self._obs(obs), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        self._hist = np.roll(self._hist, -1, axis=0)
        self._hist[-1] = np.concatenate([self._last[:BASE_DIM], a])
        obs, r, term, trunc, info = self.env.step(action)
        self._last = obs
        return self._obs(obs), r, term, trunc, info


class HistoryEncoder(nn.Module):
    """1D convolutions over time (like the RMA adaptation module)."""

    def __init__(self, length: int, latent: int = 32):
        super().__init__()
        self.length = length
        self.conv = nn.Sequential(
            nn.Conv1d(ROW_DIM, 32, 5, stride=2, padding=2), nn.ELU(),
            nn.Conv1d(32, 32, 5, stride=2, padding=2), nn.ELU(),
        )
        with torch.no_grad():
            n = self.conv(torch.zeros(1, ROW_DIM, length)).numel()
        self.fc = nn.Sequential(nn.Linear(n, 64), nn.ELU(), nn.Linear(64, latent))

    def forward(self, hist: torch.Tensor) -> torch.Tensor:  # (B, H, ROW_DIM) -> (B, latent)
        return self.fc(self.conv(hist.transpose(1, 2)).flatten(1))


class LatentExtractor(BaseFeaturesExtractor):
    """Feature extractor of oracle E_lat: [base obs, enc(privileged vector)].

    enc: MLP -> z in [-1, 1]^z_dim (tanh). Trained with PPO together with the policy.
    `z_override` lets the student replace z with its estimate without touching the network.
    """

    def __init__(self, observation_space: spaces.Box, priv_dim: int = 14, z_dim: int = 8, hidden: int = 64):
        super().__init__(observation_space, BASE_DIM + z_dim)
        self.priv_dim, self.z_dim = priv_dim, z_dim
        self.enc = nn.Sequential(nn.Linear(priv_dim, hidden), nn.ELU(), nn.Linear(hidden, z_dim), nn.Tanh())
        self.z_override: torch.Tensor | None = None

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if self.z_override is not None:
            z = self.z_override
        else:
            z = self.enc(obs[:, BASE_DIM:BASE_DIM + self.priv_dim])
        return torch.cat([obs[:, :BASE_DIM], z], dim=1)


class Student(nn.Module):
    """History encoder + head that estimates the 7 parameters in [0, 1]
    (out_act="sigmoid") or the latent z of oracle E_lat (out_act="tanh").

    cond_dim > 0: the head also receives a known conditioning input (the map
    geometry in latent mode)."""

    def __init__(self, length: int, latent: int = 32, jepa_horizon: int = 8,
                 out_dim: int = PRIV_DIM, out_act: str = "sigmoid", cond_dim: int = 0,
                 jepa_mode: str = "latent"):
        super().__init__()
        self.encoder = HistoryEncoder(length, latent)
        self.head = nn.Sequential(nn.Linear(latent + cond_dim, 64), nn.ELU(), nn.Linear(64, out_dim))
        self.out_act, self.cond_dim, self.jepa_mode = out_act, cond_dim, jepa_mode
        if jepa_mode == "bottleneck":
            # JEPA predictor with a physical bottleneck: (vehicle estimate, obs at t,
            # actions t..t+K) -> latent of the NEXT K rows (no overlap with the history).
            # It does not see the history latent: to predict well it needs a good estimate,
            # so reducing its error without labels corrects the estimate used by the oracle.
            self.predictor = nn.Sequential(
                nn.Linear(out_dim + BASE_DIM + (jepa_horizon + 1) * ACT_DIM, 128), nn.ELU(),
                nn.Linear(128, 128), nn.ELU(), nn.Linear(128, latent))
        else:
            # JEPA predictor: (latent at t, actions t..t+K-1) -> latent at t+K
            self.predictor = nn.Sequential(
                nn.Linear(latent + jepa_horizon * ACT_DIM, 128), nn.ELU(), nn.Linear(128, latent))
        self.jepa_horizon = jepa_horizon

    def forward(self, hist: torch.Tensor, cond: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(hist)
        h = self.head(torch.cat([z, cond], dim=1) if self.cond_dim else z)
        return z, (torch.sigmoid(h) if self.out_act == "sigmoid" else torch.tanh(h))


def jepa_loss(student: Student, target_enc: HistoryEncoder, z: torch.Tensor,
              actions: torch.Tensor, hist_future: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Action-conditioned latent prediction + variance penalty (VICReg)."""
    prediction = student.predictor(torch.cat([z, actions.flatten(1)], dim=1))
    with torch.no_grad():
        tgt = target_enc(hist_future)
    pred_loss = (1 - F.cosine_similarity(prediction, tgt, dim=1)).mean()
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    return pred_loss + var_loss, {"jepa_pred": pred_loss.item(), "jepa_var": var_loss.item()}


def jepa_loss_bottleneck(student: Student, target_enc: HistoryEncoder, z: torch.Tensor,
                         estimate: torch.Tensor, b: dict, mu_true: torch.Tensor | None = None,
                         var_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """JEPA through the estimate: predicts the latent (EMA target encoder) of the K future
    rows from (estimate, current obs, actions). With `mu_true` (training only, in
    simulation) also from the true parameters, so that the predictor learns a vehicle model
    conditioned on them; without labels (fine-tuning) only from the estimate."""
    acts = b["actions"].flatten(1)
    with torch.no_grad():
        tgt = target_enc(b["future"])

    def err(m):
        prediction = student.predictor(torch.cat([m, b["obs_t"], acts], dim=1))
        return (1 - F.cosine_similarity(prediction, tgt, dim=1)).mean()

    pred_est = err(estimate)
    loss, parts = pred_est, {"jepa_pred": pred_est.item()}
    if mu_true is not None:
        pred_true = err(mu_true)
        loss = loss + pred_true
        parts["jepa_pred_true"] = pred_true.item()
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    parts["jepa_var"] = var_loss.item()
    return loss + var_weight * var_loss, parts


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)


class StudentPolicy:
    """Deployable step F policy: student + frozen teacher.

    Receives the observation of the F environment (base obs, true privileged
    vector, history). Only the geometry of the true vector is used, and only when
    geometry_from_map=True (when blind, in latent mode, the centre 0.5 is used).
    """

    def __init__(self, student: Student, teacher, length: int, geometry_from_map: bool,
                 mode: str = "mu", priv_dim: int = PRIV_DIM):
        self.student, self.teacher = student.eval(), teacher
        self.length, self.geometry_from_map = length, geometry_from_map
        self.mode, self.priv_dim = mode, priv_dim
        self.extractor = teacher.policy.features_extractor if mode == "latent" else None

    def split(self, obs: np.ndarray):
        obs = np.atleast_2d(obs)
        base, priv = obs[:, :BASE_DIM], obs[:, BASE_DIM:BASE_DIM + self.priv_dim]
        hist = obs[:, BASE_DIM + self.priv_dim:].reshape(len(obs), self.length, ROW_DIM)
        return base, priv, hist

    def cond(self, priv: np.ndarray) -> np.ndarray | None:
        """Head conditioning input in latent mode: map geometry (or the centre)."""
        if self.mode != "latent":
            return None
        g = np.asarray(priv)[:, GEOM].astype(np.float32)
        return g if self.geometry_from_map else np.full_like(g, 0.5)

    @torch.no_grad()
    def target(self, priv) -> torch.Tensor:
        """What the student must estimate: mu (7) or the oracle's z."""
        priv = torch.as_tensor(np.asarray(priv), dtype=torch.float32)
        return self.extractor.enc(priv) if self.mode == "latent" else priv[:, :self.priv_dim]

    @torch.no_grad()
    def estimate(self, obs: np.ndarray) -> np.ndarray:
        _, priv, hist = self.split(obs)
        c = self.cond(priv)
        estimate = self.student(torch.as_tensor(hist, dtype=torch.float32),
                           None if c is None else torch.as_tensor(c))[1].numpy()
        if self.mode == "mu" and self.geometry_from_map:
            estimate[:, GEOM] = priv[:, GEOM]
        return estimate

    def act_with(self, base: np.ndarray, estimate: np.ndarray) -> np.ndarray:
        """Teacher action given the student's estimate (mu or z)."""
        if self.mode == "mu":
            return self.teacher.predict(np.concatenate([base, estimate], axis=1), deterministic=True)[0]
        dummy = np.zeros((len(base), self.priv_dim), np.float32)
        self.extractor.z_override = torch.as_tensor(estimate, dtype=torch.float32)
        try:
            return self.teacher.predict(np.concatenate([base, dummy], axis=1), deterministic=True)[0]
        finally:
            self.extractor.z_override = None

    def act(self, obs: np.ndarray) -> np.ndarray:
        single = np.ndim(obs) == 1
        a = self.act_with(np.atleast_2d(obs)[:, :BASE_DIM], self.estimate(obs))
        return a[0] if single else a

    __call__ = act


def save_student(path: Path, student: Student, meta: dict) -> None:
    torch.save({"state_dict": student.state_dict(), "meta": meta}, path)


def load_student(path: str, geometry_from_map: bool | None = None) -> StudentPolicy:
    """Loads student.pt and its teacher (path stored in meta)."""
    from stable_baselines3 import PPO

    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    mode = m.get("mode", "mu")
    teacher = PPO.load(m["teacher"], device="cpu")
    student, priv_dim = make_student(m["history_len"], m["latent"], m["jepa_horizon"], mode, teacher,
                                     m.get("jepa_mode", "latent"))
    student.load_state_dict(ck["state_dict"])
    gfm = m["geometry_from_map"] if geometry_from_map is None else geometry_from_map
    return StudentPolicy(student, teacher, m["history_len"], gfm, mode, priv_dim)


def make_student(length: int, latent: int, jepa_horizon: int, mode: str, teacher,
                 jepa_mode: str = "latent") -> tuple[Student, int]:
    """Student for the requested mode and width of the teacher's privileged vector.

    In mu mode the student estimates everything the teacher receives: 7 parameters (E, E_pert)
    or 14 if the teacher also knows the unmodelled dynamics (E_full)."""
    if mode == "latent":
        ex = teacher.policy.features_extractor
        return Student(length, latent, jepa_horizon, ex.z_dim, "tanh", GEOM.stop), ex.priv_dim
    priv_dim = int(teacher.observation_space.shape[0]) - BASE_DIM
    return Student(length, latent, jepa_horizon, priv_dim, jepa_mode=jepa_mode), priv_dim


def target_encoder(student: Student) -> HistoryEncoder:
    t = copy.deepcopy(student.encoder)
    for p in t.parameters():
        p.requires_grad_(False)
    return t


class StudentEstimateObs(gym.Wrapper):
    """A-RMA: the oracle's observation with the student's estimate instead of the ground truth.

    Wraps a student environment (base obs + true privileged vector + history) and returns
    [base obs, frozen student's estimate], in the shape the oracle expects. This way PPO can
    keep training the oracle's policy on the estimates (with their errors) it will see when
    deployed, instead of on the true parameters (Kumar et al. 2021, fine-tuning phase;
    "A-RMA" in Zhou et al.).
    """

    def __init__(self, env: gym.Env, student_path: str):
        super().__init__(env)
        torch.set_num_threads(1)
        self.policy = load_student(student_path)
        n = BASE_DIM + self.policy.priv_dim
        inner = env.observation_space
        self.observation_space = spaces.Box(low=inner.low[:n], high=inner.high[:n], dtype=np.float32)

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        estimate = self.policy.estimate(obs[None])[0]
        return np.concatenate([obs[:BASE_DIM], estimate]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._obs(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._obs(obs), r, term, trunc, info
