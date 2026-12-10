"""Fin de calle oblicuo (17 nov 2026): las filas acaban escalonadas sobre una recta que no es perpendicular a
ellas, como en una parcela triangular o trapezoidal."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from simulador import CHOQUE, EXITO, VIVO, SimLote  # noqa: E402

from headland_rl.classical.hybrid_astar import plan  # noqa: E402
from headland_rl.envs.geometry import check_footprint_collision, footprint_min_row_distance, goal_pose  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402


def _p(ang: float, **kw) -> EpisodeParams:
    return EpisodeParams(vehicle=VehicleParams(), crop=CropParams(end_angle_deg=ang, **kw))


def _choca(p: EpisodeParams, x: float, y: float) -> str:
    return check_footprint_collision(0.0, 0.0, 0.0, p, np.array([[x, y]]))[1]


def test_geometria_del_fin_de_calle_oblicuo():
    p = _p(20.0)  # calles de 2,5 m, filas de 0,5 m, cabecera de 6 m (+1 m de margen)
    t = math.tan(math.radians(20.0))
    assert goal_pose(p) == pytest.approx([2.5, 2.5 * t, -math.pi / 2])  # la calle de destino empieza mas adelante
    # la fila entre la calle de salida y la de destino (centro en x = 1,25) acaba en y = 1,25 t = 0,455
    assert _choca(p, 1.25, 0.40) == "vine_row" and _choca(p, 1.25, 0.50) == ""
    # la del otro lado (centro en x = -1,25) acaba mas atras, en y = -0,455
    assert _choca(p, -1.25, -0.40) == "" and _choca(p, -1.25, -0.50) == "vine_row"
    # dentro de una calle no hay fila, a cualquier altura
    assert _choca(p, 0.0, -2.0) == "" and _choca(p, 2.5, -2.0) == ""
    # el borde de la cabecera es paralelo al fin de calle, a 7 m en perpendicular
    arriba = 7.0 / math.cos(math.radians(20.0))
    assert _choca(p, 0.0, arriba - 0.01) == "" and _choca(p, 0.0, arriba + 0.01) == "out_of_bounds_top"
    assert _choca(p, 2.5, 2.5 * t + arriba - 0.01) == "" and _choca(p, 2.5, 2.5 * t + arriba + 0.01) == "out_of_bounds_top"
    # la holgura con las filas solo cuenta donde hay fila al lado
    assert footprint_min_row_distance(0.0, 0.0, 0.0, p, np.array([[0.9, -1.0]])) == pytest.approx(0.1)
    assert footprint_min_row_distance(0.0, 0.0, 0.0, p, np.array([[0.9, 0.44]])) == pytest.approx(0.1)
    assert footprint_min_row_distance(0.0, 0.0, 0.0, p, np.array([[0.9, 0.47]])) == math.inf


def test_angulo_cero_es_el_simulador_de_siempre():
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(-3, 6, 4000), rng.uniform(-6, 8, 4000)])
    a, b = _p(0.0), EpisodeParams(vehicle=VehicleParams(), crop=CropParams())
    for q in pts:
        assert _choca(a, *q) == _choca(b, *q)
    assert np.array_equal(goal_pose(a), goal_pose(b))


def _acciones(rng, n):
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


@pytest.mark.parametrize("ang", [-25.0, -10.0, 15.0, 30.0])
@pytest.mark.parametrize("seed", range(3))
def test_simlote_reproduce_el_entorno_con_fin_oblicuo(ang, seed):
    """El simulador interno del planificador da lo mismo que el entorno tambien con el fin de calle oblicuo."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500,
                                            fixed_crop=CropParams(end_angle_deg=ang)))
    base = env.unwrapped
    env.reset(seed=seed)
    assert base.params.crop.end_angle_deg == ang
    rng = np.random.default_rng(seed)
    for a in _acciones(rng, 7):
        env.step(a)
    sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
    base._min_row_dist = math.inf
    motivos = {"": 0, "out_of_bounds_top": 1, "out_of_bounds_bottom": 2, "out_of_bounds_side": 3, "vine_row": 4}
    for a in _acciones(rng, 400):
        assert np.allclose(sim.obs()[0], base._get_obs()[:12], atol=1e-5)
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (3, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9)
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.fila[0], info["min_row_dist"], abs_tol=1e-9)
        fin = sim.fin[0]
        assert (fin == EXITO) == bool(info["success"]) and (fin == CHOQUE) == bool(info["collided"])
        if info["collided"]:
            assert sim.motivo[0] == motivos[info["collision_reason"]]
        if term or trunc:
            assert fin != VIVO
            break


@pytest.mark.parametrize("ang", [-15.0, 15.0])
def test_el_planificador_clasico_y_seguir_por_la_calle_con_fin_oblicuo(ang):
    p = _p(ang, headland_width=9.0)
    poses, _ = plan(p, max_exp=80_000, max_segments=5)
    assert poses is not None
    g = goal_pose(p)
    assert math.hypot(poses[-1][0] - g[0], poses[-1][1] - g[1]) < 0.25  # llega a la entrada desplazada
    assert all(not check_footprint_collision(*q, p)[0] for q in poses[::5])
    env = HeadlandTurnEnv(dt=0.1)
    env.reset(seed=0, options={"params": p, "start": [g[0], g[1] + 0.2, g[2]]})
    r = env.continuar_en_calle(3.0)
    assert r["ok"] and r["avance"] >= 3.0
