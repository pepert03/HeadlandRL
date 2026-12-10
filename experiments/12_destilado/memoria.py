"""Red destilada CON MEMORIA (experimento 12, segunda parte).

La red sin memoria se queda en el 81-82 % aunque se doblen los datos: cuando se para no vuelve a arrancar, porque
el planificador recuerda que estaba haciendo (que politica seguia, cuanto le queda de una marcha atras) y ella no.
Esta red recibe ademas el historial de los ultimos 32 pasos (lo observado y la orden ejecutada en cada uno), el
mismo que usa el alumno del paso F, resumido por un codificador convolucional. Y aprende, ademas de la orden del
planificador, en que estaba este: siguiendo una politica, parado o en una maniobra de recuperacion.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from headland_rl.adaptation import BASE_DIM, PRIV_DIM, ROW_DIM, HistoryEncoder  # noqa: E402

ENTRADA = BASE_DIM + PRIV_DIM  # 19: observacion base, geometria del mapa y vehiculo identificado
MODOS = ("pol", "parar", "recc")  # lo que hace el planificador: seguir una politica, parar o recuperarse


class RedMemoria(nn.Module):
    def __init__(self, hist: int = 32, latente: int = 32, ocultas: tuple[int, ...] = (256, 256)):
        super().__init__()
        self.hist, self.latente, self.ocultas = hist, latente, tuple(ocultas)
        self.enc = HistoryEncoder(hist, latente)
        capas, n = [], ENTRADA + latente
        for h in ocultas:
            capas += [nn.Linear(n, h), nn.Tanh()]
            n = h
        self.cuerpo = nn.Sequential(*capas)
        self.accion = nn.Linear(n, 2)
        self.modo = nn.Linear(n, len(MODOS))

    def forward(self, x: torch.Tensor, hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x (B, 19); hist (B, H, 14), la fila mas antigua primero. Devuelve la orden y los logits del modo."""
        h = self.cuerpo(torch.cat([x, self.enc(hist)], dim=1))
        return self.accion(h), self.modo(h)

    @torch.no_grad()
    def actuar(self, x: np.ndarray, hist: np.ndarray) -> np.ndarray:
        a, _ = self(torch.as_tensor(x[None], dtype=torch.float32), torch.as_tensor(hist[None], dtype=torch.float32))
        return np.clip(a[0].numpy(), -1.0, 1.0)


def guardar(path: Path, red: RedMemoria, meta: dict) -> None:
    torch.save({"state_dict": red.state_dict(),
                "meta": {"hist": red.hist, "latente": red.latente, "ocultas": list(red.ocultas), **meta}}, path)


def cargar(path: str) -> RedMemoria:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    red = RedMemoria(m["hist"], m["latente"], tuple(m["ocultas"]))
    red.load_state_dict(ck["state_dict"])
    return red.eval()


def historial_de_obs(obs: np.ndarray, hist: int = 32) -> np.ndarray:
    """El historial (H, 14) tal como viene en la observacion del entorno del paso F (HistoryObs)."""
    return np.asarray(obs, np.float32)[ENTRADA:ENTRADA + hist * ROW_DIM].reshape(hist, ROW_DIM)


def ventanas(filas: np.ndarray, t: np.ndarray, idx: np.ndarray, hist: int) -> np.ndarray:
    """Historial que veia la red en cada paso `idx`: las `hist` filas anteriores de su episodio (ceros antes del
    principio). `filas` (N, 14) = (observacion base, orden ejecutada) de todos los pasos; `t`, paso dentro del
    episodio. Es la misma ventana que construye HistoryObs."""
    off = np.arange(-hist, 0)
    src = idx[:, None] + off[None]
    valido = off[None] >= -t[idx][:, None]
    out = filas[np.where(valido, src, 0)]
    out[~valido] = 0.0
    return out
