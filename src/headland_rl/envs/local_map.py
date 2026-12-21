"""Local occupancy map seen from the vehicle (experiment 30).

A square grid centred on the rear axle and aligned with the vehicle: row i runs from back to front and
column j from right to left. Each cell holds the fraction of its area that is occupied (vine rows, side
walls or the outer edge of the headland), from 0 to 255. This is what an all-round sensor would give,
without occlusions or noise. It replaces the 3 vineyard numbers (row spacing, headland width and lanes to
the target): the vineyard layout no longer has to be described with a fixed scheme.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .geometry import is_occupied

GRID_SIZE = 32  # cells per side
CELL_SIZE = 0.5  # metres per cell: the grid covers 16 m x 16 m
SUB = 4  # sample points per cell and axis used to measure the occupied fraction (16 points per cell)


@lru_cache(maxsize=8)
def _grid(n: int, cell: float, samples: int) -> tuple[np.ndarray, np.ndarray]:
    c = (np.arange(n * samples) + 0.5) * (cell / samples) - n * cell / 2.0
    u, w = np.meshgrid(c, c, indexing="ij")  # u: forward; w: to the left
    u, w = u.ravel(), w.ravel()
    u.flags.writeable = w.flags.writeable = False
    return u, w


def occupancy_map(x: float, y: float, th: float, crop, n: int = GRID_SIZE, cell: float = CELL_SIZE, samples: int = SUB) -> np.ndarray:
    """(n, n) uint8 grid with the occupancy around the rear-axle pose (x, y, th)."""
    u, w = _grid(n, cell, samples)
    c, s = math.cos(th), math.sin(th)
    occ = is_occupied(x + c * u - s * w, y + s * u + c * w, crop)
    return np.round(255.0 * occ.reshape(n, samples, n, samples).mean(axis=(1, 3))).astype(np.uint8)
