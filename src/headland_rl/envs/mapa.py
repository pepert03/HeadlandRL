"""Mapa local de ocupacion visto desde el vehiculo (experimento 30).

Una rejilla cuadrada centrada en el eje trasero y orientada como el vehiculo: la fila i avanza de atras a
delante y la columna j de derecha a izquierda. Cada celda vale la parte de su superficie que esta ocupada (filas
de vinas, paredes laterales o borde exterior de la cabecera), de 0 a 255. Es lo que daria un sensor que ve
alrededor, sin oclusiones ni ruido. Sustituye a los 3 numeros del vinedo (separacion entre filas, ancho de
cabecera y calles hasta el destino): la forma del vinedo ya no hay que describirla con un esquema fijo.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .geometry import ocupado

LADO = 32  # celdas por lado
CELDA = 0.5  # metros por celda: la rejilla cubre 16 m x 16 m
SUB = 4  # puntos por celda y eje con los que se mide la parte ocupada (16 puntos por celda)


@lru_cache(maxsize=8)
def _rejilla(n: int, celda: float, sub: int) -> tuple[np.ndarray, np.ndarray]:
    c = (np.arange(n * sub) + 0.5) * (celda / sub) - n * celda / 2.0
    u, w = np.meshgrid(c, c, indexing="ij")  # u: hacia delante; w: hacia la izquierda
    u, w = u.ravel(), w.ravel()
    u.flags.writeable = w.flags.writeable = False
    return u, w


def mapa_local(x: float, y: float, th: float, crop, n: int = LADO, celda: float = CELDA, sub: int = SUB) -> np.ndarray:
    """Rejilla (n, n) uint8 con lo ocupado alrededor de la pose (x, y, th) del eje trasero."""
    u, w = _rejilla(n, celda, sub)
    c, s = math.cos(th), math.sin(th)
    occ = ocupado(x + c * u - s * w, y + s * u + c * w, crop)
    return np.round(255.0 * occ.reshape(n, sub, n, sub).mean(axis=(1, 3))).astype(np.uint8)
