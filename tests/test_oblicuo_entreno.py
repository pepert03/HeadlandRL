"""Experimento 13: entrenar con el fin de calle oblicuo (angulo sorteado en cada escenario)."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from headland_rl.envs.geometry import goal_pose  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, DomainRanges, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.randomization import sample_episode_params  # noqa: E402


def test_sin_rango_de_angulo_el_sorteo_es_el_de_siempre():
    """Con el rango por defecto (0, 0) se sortea exactamente lo mismo que antes del experimento 13."""
    a, b = np.random.default_rng(5), np.random.default_rng(5)
    r = DomainRanges()
    for _ in range(50):
        p = sample_episode_params("joint", a, VehicleParams(), CropParams(), r)
        q = sample_episode_params("joint", b, VehicleParams(), CropParams(), r)
        assert p == q and p.crop.end_angle_deg == 0.0


def test_con_rango_de_angulo_se_sortea_y_lo_demas_no_cambia():
    r0, r1 = DomainRanges(), replace(DomainRanges(), end_angle_deg=(-35.0, 35.0))
    a, b = np.random.default_rng(7), np.random.default_rng(7)
    angs = []
    for _ in range(300):
        p = sample_episode_params("joint", a, VehicleParams(), CropParams(), r0)
        q = sample_episode_params("joint", b, VehicleParams(), CropParams(), r1)
        angs.append(q.crop.end_angle_deg)
        # el angulo se sortea el ultimo del cultivo: el vinedo es el mismo, solo cambia el angulo
        assert q.crop.row_spacing == p.crop.row_spacing and q.crop.n_lanes == p.crop.n_lanes
        assert q.crop.headland_width == p.crop.headland_width
        a.uniform()  # mantiene los dos generadores alineados (b gasto un numero mas en el angulo)
    angs = np.array(angs)
    assert angs.min() >= -35 and angs.max() <= 35 and angs.min() < -25 and angs.max() > 25
    assert abs(angs.mean()) < 5


def test_la_observacion_lleva_el_angulo_en_el_destino_y_no_cambia_de_tamano():
    """La politica deduce el angulo de la posicion del destino; el vector privilegiado sigue siendo de 7."""
    env = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1)
    for ang in (0.0, 20.0, -30.0):
        p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams(n_lanes=2, end_angle_deg=ang))
        obs, _ = env.reset(seed=0, options={"params": p, "start": [0.0, 0.0, math.pi / 2]})
        assert obs.shape == (12 + 7,)
        g = goal_pose(p)
        assert math.isclose(obs[0] + obs[6], g[0], abs_tol=1e-5) and math.isclose(obs[1] + obs[7], g[1], abs_tol=1e-5)
        assert math.isclose(obs[7], 5.0 * math.tan(math.radians(ang)), abs_tol=1e-5)
