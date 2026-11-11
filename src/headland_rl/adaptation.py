"""Paso F: adaptacion en linea (alumno que imita al oraculo E).

El oraculo E recibe los 7 parametros reales del episodio (geometria + vehiculo).
El alumno no los recibe: un codificador del historial reciente (observaciones
propioceptivas y acciones de los ultimos `history_len` pasos) los estima, y la
politica de E, congelada, actua con la estimacion (estilo RMA, Kumar et al. 2021).

La dinamica del vehiculo (L, delta_max, tau_v, tau_delta) se puede deducir de
como responde a las ordenes; la geometria del vinedo no. En el despliegue real la
geometria viene del mapa GNSS del vinedo, asi que el alumno admite dos modos:
  geometry_from_map=True  -> separacion, cabecera y calles se toman del mapa
                              (aqui, los valores reales) y solo se estima la dinamica;
  geometry_from_map=False -> se estiman los 7 (alumno totalmente ciego).

Objetivo autosupervisado opcional (jepa_weight > 0), estilo JEPA condicionado a
acciones: desde el latente del historial en t y las acciones t..t+K-1 se predice
el latente del historial en t+K que da un codificador objetivo (media movil EMA
del codificador, sin gradiente). Una penalizacion de varianza (VICReg) evita el
colapso. No necesita etiquetas, lo que permite adaptar el codificador con datos
del vehiculo real, donde los parametros no se conocen.

Dos modos de alumno:
  mode="mu"     -> estima los 7 parametros y se los pasa a E (pasos F, F_jepa);
  mode="latent" -> RMA original: el oraculo E_lat no recibe parametros sino un
                   resumen z = enc(parametros + dinamica no modelada) aprendido con
                   PPO de extremo a extremo (LatentExtractor); el alumno estima z
                   directamente desde el historial (y la geometria del mapa), asi
                   que la politica puede usar lo que no cabe en 7 numeros.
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

BASE_DIM = 12  # observacion propioceptiva + objetivo (ver HeadlandTurnEnv._get_obs)
ACT_DIM = 2
ROW_DIM = BASE_DIM + ACT_DIM
PRIV_DIM = 7  # separacion, cabecera, calles, L, delta_max, tau_v, tau_delta
GEOM = slice(0, 3)
PRIV_NAMES = ["separacion", "cabecera", "calles", "L", "delta_max", "tau_v", "tau_delta"]


class HistoryObs(gym.Wrapper):
    """Anade a la observacion los ultimos `length` pares (obs base, accion).

    Fila k del historial = (obs base en t-length+k, accion tomada en ese paso),
    la mas antigua primero, con ceros antes del inicio del episodio. La accion es
    la que da la politica (en [-1, 1] si va por encima de NormalizedActions).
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
    """Convoluciones 1D sobre el tiempo (como el modulo de adaptacion de RMA)."""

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
    """Extractor del oraculo E_lat: [obs base, enc(vector privilegiado)].

    enc: MLP -> z en [-1, 1]^z_dim (tanh). Se entrena con PPO junto a la politica.
    `z_override` permite al alumno sustituir z por su estimacion sin tocar la red.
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
    """Codificador del historial + cabeza que estima los 7 parametros en [0, 1]
    (out_act="sigmoid") o el latente z del oraculo E_lat (out_act="tanh").

    cond_dim > 0: la cabeza recibe ademas un condicionante conocido (la geometria
    del mapa en el modo latente)."""

    def __init__(self, length: int, latent: int = 32, jepa_horizon: int = 8,
                 out_dim: int = PRIV_DIM, out_act: str = "sigmoid", cond_dim: int = 0,
                 jepa_mode: str = "latent"):
        super().__init__()
        self.encoder = HistoryEncoder(length, latent)
        self.head = nn.Sequential(nn.Linear(latent + cond_dim, 64), nn.ELU(), nn.Linear(64, out_dim))
        self.out_act, self.cond_dim, self.jepa_mode = out_act, cond_dim, jepa_mode
        if jepa_mode == "bottleneck":
            # predictor JEPA con cuello de botella fisico: (estimacion del vehiculo, obs en t,
            # acciones t..t+K) -> latente de las K filas SIGUIENTES (sin solape con el historial).
            # No ve el latente del historial: para predecir bien necesita una buena estimacion,
            # asi que reducir su error sin etiquetas corrige la estimacion que usa el oraculo.
            self.predictor = nn.Sequential(
                nn.Linear(out_dim + BASE_DIM + (jepa_horizon + 1) * ACT_DIM, 128), nn.ELU(),
                nn.Linear(128, 128), nn.ELU(), nn.Linear(128, latent))
        else:
            # predictor JEPA: (latente en t, acciones t..t+K-1) -> latente en t+K
            self.predictor = nn.Sequential(
                nn.Linear(latent + jepa_horizon * ACT_DIM, 128), nn.ELU(), nn.Linear(128, latent))
        self.jepa_horizon = jepa_horizon

    def forward(self, hist: torch.Tensor, cond: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(hist)
        h = self.head(torch.cat([z, cond], dim=1) if self.cond_dim else z)
        return z, (torch.sigmoid(h) if self.out_act == "sigmoid" else torch.tanh(h))


def jepa_loss(student: Student, target_enc: HistoryEncoder, z: torch.Tensor,
              actions: torch.Tensor, hist_future: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Prediccion latente condicionada a acciones + penalizacion de varianza (VICReg)."""
    pred = student.predictor(torch.cat([z, actions.flatten(1)], dim=1))
    with torch.no_grad():
        tgt = target_enc(hist_future)
    pred_loss = (1 - F.cosine_similarity(pred, tgt, dim=1)).mean()
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    return pred_loss + var_loss, {"jepa_pred": pred_loss.item(), "jepa_var": var_loss.item()}


def jepa_loss_bottleneck(student: Student, target_enc: HistoryEncoder, z: torch.Tensor,
                         est: torch.Tensor, b: dict, mu_true: torch.Tensor | None = None,
                         var_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """JEPA a traves de la estimacion: predice el latente (codificador objetivo EMA) de las K
    filas futuras desde (estimacion, obs actual, acciones). Con `mu_true` (solo al entrenar,
    en simulacion) tambien desde los parametros reales, para que el predictor aprenda un
    modelo del vehiculo condicionado a ellos; sin etiquetas (reajuste) solo con la estimacion."""
    acts = b["actions"].flatten(1)
    with torch.no_grad():
        tgt = target_enc(b["future"])

    def err(m):
        pred = student.predictor(torch.cat([m, b["obs_t"], acts], dim=1))
        return (1 - F.cosine_similarity(pred, tgt, dim=1)).mean()

    pred_est = err(est)
    loss, parts = pred_est, {"jepa_pred": pred_est.item()}
    if mu_true is not None:
        pred_true = err(mu_true)
        loss = loss + pred_true
        parts["jepa_pred_real"] = pred_true.item()
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    parts["jepa_var"] = var_loss.item()
    return loss + var_weight * var_loss, parts


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float) -> None:
    for pt, po in zip(target.parameters(), online.parameters()):
        pt.mul_(tau).add_(po.detach(), alpha=1 - tau)


class StudentPolicy:
    """Politica desplegable del paso F: alumno + profesor congelado.

    Recibe la observacion del entorno de F (obs base, vector privilegiado real,
    historial). Del vector real solo se usa la geometria cuando
    geometry_from_map=True (a ciegas, en el modo latente, se usa el centro 0.5).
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
        """Condicionante de la cabeza en modo latente: geometria del mapa (o el centro)."""
        if self.mode != "latent":
            return None
        g = np.asarray(priv)[:, GEOM].astype(np.float32)
        return g if self.geometry_from_map else np.full_like(g, 0.5)

    @torch.no_grad()
    def target(self, priv) -> torch.Tensor:
        """Lo que el alumno debe estimar: mu (7) o el z del oraculo."""
        priv = torch.as_tensor(np.asarray(priv), dtype=torch.float32)
        return self.extractor.enc(priv) if self.mode == "latent" else priv[:, :self.priv_dim]

    @torch.no_grad()
    def estimate(self, obs: np.ndarray) -> np.ndarray:
        _, priv, hist = self.split(obs)
        c = self.cond(priv)
        est = self.student(torch.as_tensor(hist, dtype=torch.float32),
                           None if c is None else torch.as_tensor(c))[1].numpy()
        if self.mode == "mu" and self.geometry_from_map:
            est[:, GEOM] = priv[:, GEOM]
        return est

    def act_with(self, base: np.ndarray, est: np.ndarray) -> np.ndarray:
        """Accion del profesor con la estimacion del alumno (mu o z)."""
        if self.mode == "mu":
            return self.teacher.predict(np.concatenate([base, est], axis=1), deterministic=True)[0]
        dummy = np.zeros((len(base), self.priv_dim), np.float32)
        self.extractor.z_override = torch.as_tensor(est, dtype=torch.float32)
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
    """Carga student.pt y su profesor (ruta guardada en meta)."""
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
    """Alumno del modo pedido y ancho del vector privilegiado del profesor.

    En modo mu el alumno estima todo lo que recibe el profesor: 7 parametros (E, E_pert)
    o 14 si el profesor conoce tambien la dinamica no modelada (E_full)."""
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
    """A-RMA: la observacion del oraculo con la estimacion del alumno en lugar de la verdad.

    Envuelve el entorno de un alumno (obs base + vector privilegiado real + historial) y
    devuelve [obs base, estimacion del alumno congelado], con la forma que espera el oraculo.
    Asi PPO puede seguir entrenando la politica del oraculo con las estimaciones (con sus
    errores) que vera al desplegarse, en lugar de con los parametros reales (Kumar et al.
    2021, fase de afinado; "A-RMA" en Zhou et al.).
    """

    def __init__(self, env: gym.Env, student_path: str):
        super().__init__(env)
        torch.set_num_threads(1)
        self.policy = load_student(student_path)
        n = BASE_DIM + self.policy.priv_dim
        inner = env.observation_space
        self.observation_space = spaces.Box(low=inner.low[:n], high=inner.high[:n], dtype=np.float32)

    def _obs(self, obs: np.ndarray) -> np.ndarray:
        est = self.policy.estimate(obs[None])[0]
        return np.concatenate([obs[:BASE_DIM], est]).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._obs(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self._obs(obs), r, term, trunc, info
