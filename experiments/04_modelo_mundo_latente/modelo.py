"""Modelo del mundo latente: s_t = f(obs base, geometria del mapa, historial).

Transicion residual s_{t+1} = s_t + g(s_t, a_t) y cabezas de riesgo de choque y
de error respecto al objetivo (dpos [m], dtheta [rad]). El objetivo de la
transicion es el latente que da un codificador EMA del estado siguiente (JEPA),
asi que no reconstruye observaciones.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from headland_rl.adaptation import ACT_DIM, BASE_DIM, GEOM, PRIV_DIM, ROW_DIM, HistoryEncoder

N_GEOM = GEOM.stop - GEOM.start


class StateEncoder(nn.Module):
    def __init__(self, history_len: int, latent: int = 64):
        super().__init__()
        self.hist = HistoryEncoder(history_len, 32)
        self.mlp = nn.Sequential(nn.Linear(BASE_DIM + N_GEOM + 32, 128), nn.ELU(), nn.Linear(128, latent))
        self.history_len = history_len

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs del entorno de F_pert: [base (12), mu (7), historial (H*14)]. Del mu solo usa la geometria
        (la del mapa), no el vehiculo: el modelo es desplegable, el vehiculo lo deduce del historial."""
        base = obs[:, :BASE_DIM]
        geom = obs[:, BASE_DIM + GEOM.start:BASE_DIM + GEOM.stop]
        hist = obs[:, BASE_DIM + PRIV_DIM:].reshape(len(obs), self.history_len, ROW_DIM)
        return self.mlp(torch.cat([base, geom, self.hist(hist)], dim=1))


class LatentWorldModel(nn.Module):
    def __init__(self, history_len: int, latent: int = 64):
        super().__init__()
        self.enc = StateEncoder(history_len, latent)
        self.trans = nn.Sequential(nn.Linear(latent + ACT_DIM, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                                   nn.Linear(256, latent))
        self.collision = nn.Sequential(nn.Linear(latent, 64), nn.ELU(), nn.Linear(64, 1))
        self.goal = nn.Sequential(nn.Linear(latent, 64), nn.ELU(), nn.Linear(64, 2))
        self.latent = latent

    def step(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return s + self.trans(torch.cat([s, a], dim=-1))

    def risk(self, s: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.collision(s)).squeeze(-1)

    def goal_error(self, s: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.goal(s))  # (dpos, dtheta) >= 0

    @torch.no_grad()
    def imagine(self, s0: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """s0 (N, latent), actions (N, T, 2) -> riesgo (N, T) y error al objetivo (N, T, 2)."""
        s, risks, goals = s0, [], []
        for t in range(actions.shape[1]):
            s = self.step(s, actions[:, t])
            risks.append(self.risk(s))
            goals.append(self.goal_error(s))
        return torch.stack(risks, 1), torch.stack(goals, 1)


def ema_copy(model: nn.Module) -> nn.Module:
    t = copy.deepcopy(model)
    for p in t.parameters():
        p.requires_grad_(False)
    return t


def save(path, model: LatentWorldModel, meta: dict) -> None:
    torch.save({"state_dict": model.state_dict(), "meta": meta}, path)


def load(path) -> LatentWorldModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = LatentWorldModel(ck["meta"]["history_len"], ck["meta"]["latent"])
    m.load_state_dict(ck["state_dict"])
    return m.eval()
