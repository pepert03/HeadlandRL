"""Biblioteca de escenarios de entrenamiento con su referencia (scripts/build_scenario_library.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .params import CropParams, EpisodeParams, VehicleParams


class ScenarioLibrary:
    """Escenarios factibles con pose de salida y camino guia Hybrid A*."""

    def __init__(self, path: str | Path):
        data = np.load(path)
        self.path = str(path)
        self._poses = data["poses"].astype(np.float64)
        self._offsets = data["offsets"]
        self._scen = json.loads(str(data["scenarios"]))
        self.meta = json.loads(str(data["meta"]))

    def __len__(self) -> int:
        return len(self._scen)

    def get(self, i: int) -> tuple[EpisodeParams, np.ndarray, np.ndarray]:
        """(parametros, pose de salida, referencia (N,3)) del escenario i."""
        s = self._scen[i]
        p = EpisodeParams(vehicle=VehicleParams(**s["params"]["vehicle"]),
                          crop=CropParams(**s["params"]["crop"]))
        ref = self._poses[self._offsets[i]:self._offsets[i + 1]]
        return p, np.asarray(s["start"], dtype=np.float64), ref
