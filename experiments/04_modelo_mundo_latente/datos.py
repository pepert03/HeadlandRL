"""Datos del modelo del mundo: reconstruye la observacion completa del entorno de F_pert (467 numeros)
a partir de los pasos guardados por recoger_datos.py, y da ventanas de K pasos para entrenar.

Observacion en t: [obs19_t, historial], con historial = filas (obs base_j, accion_j) para
j = t-H .. t-1, la mas antigua primero y ceros antes del inicio del episodio (como HistoryObs).
"""
from __future__ import annotations

import numpy as np
import torch

from headland_rl.adaptation import BASE_DIM, ROW_DIM


class WorldData:
    def __init__(self, paths: list[str], history_len: int = 32):
        parts = [np.load(p) for p in paths]
        cat = lambda k: np.concatenate([d[k] for d in parts])  # noqa: E731
        # identificadores de episodio unicos entre ficheros
        eps, off = [], 0
        for d in parts:
            eps.append(d["episode"] + off)
            off += int(d["episode"].max()) + 1
        self.episode = np.concatenate(eps)
        self.obs19 = torch.as_tensor(cat("obs19"))
        self.next19 = torch.as_tensor(cat("next19"))
        self.act = torch.as_tensor(cat("act"))
        self.collided = torch.as_tensor(cat("collided").astype(np.float32))
        self.goal = torch.as_tensor(cat("goal"))
        self.end = cat("term") | cat("trunc")
        self.end_t = torch.as_tensor(self.end)
        self.driver, self.noise = cat("driver"), cat("noise")
        self.H = history_len
        n = len(self.episode)
        start = np.r_[True, self.episode[1:] != self.episode[:-1]]
        self.ep_start = torch.as_tensor(np.maximum.accumulate(np.where(start, np.arange(n), 0)))
        self.rows = torch.cat([self.obs19[:, :BASE_DIM], self.act], 1)  # (n, ROW_DIM)
        self.n = n

    def _history(self, i: torch.Tensor, upto_incl: bool) -> torch.Tensor:
        """Historial (B, H*ROW_DIM) de la observacion en i (upto_incl=False) o de la siguiente (True)."""
        last = i if upto_incl else i - 1                      # ultima fila incluida
        j = last[:, None] - torch.arange(self.H - 1, -1, -1)[None]  # (B, H), la mas antigua primero
        ok = j >= self.ep_start[i][:, None]
        rows = self.rows[j.clamp(min=0)] * ok[..., None]
        return rows.reshape(len(i), self.H * ROW_DIM)

    def obs(self, i: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.obs19[i], self._history(i, False)], 1)

    def next_obs(self, i: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.next19[i], self._history(i, True)], 1)

    def indices(self, episodes: np.ndarray | None = None) -> np.ndarray:
        """Pasos (inicios de ventana) de esos episodios. La ventana i..i+K-1 puede cruzar el final del
        episodio: los pasos posteriores se enmascaran con alive()."""
        idx = np.arange(self.n)
        return idx if episodes is None else idx[np.isin(self.episode, episodes)]

    def alive(self, i: torch.Tensor, K: int) -> torch.Tensor:
        """(B, K): el paso i+k pertenece al episodio de i (no ha terminado antes)."""
        end = self.end_t
        m = torch.ones(len(i), K, dtype=torch.bool)
        for k in range(1, K):
            prev = (i + k - 1).clamp(max=self.n - 1)
            m[:, k] = m[:, k - 1] & ~end[prev] & (i + k < self.n)
        return m

    def take(self, x: torch.Tensor, i: torch.Tensor, K: int) -> torch.Tensor:
        """x[i + k] para k < K (B, K, ...), con indices recortados al final (enmascarar con alive)."""
        j = (i[:, None] + torch.arange(K)[None]).clamp(max=self.n - 1)
        return x[j]

    def split_episodes(self, frac_val: float = 0.1, seed: int = 0):
        u = np.unique(self.episode)
        rng = np.random.default_rng(seed)
        rng.shuffle(u)
        nv = int(len(u) * frac_val)
        return np.sort(u[nv:]), np.sort(u[:nv])
