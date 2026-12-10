"""Experimento 32: entrenar el modelo del mundo sin el camino guia de Hybrid A* (premio y salidas)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/21_latente"))

from headland_rl.config import build_env, load_config
from headland_rl.envs.geometry import check_footprint_collision, pose_errors

LIB = ROOT / "data/libraries/joint_v1.npz"
needs_lib = pytest.mark.skipif(not LIB.exists(), reason="falta la biblioteca de escenarios")


def _env(config="train_lat_mj_c6e", **extra):
    cfg = load_config(str(ROOT / f"configs/{config}.yaml"))
    cfg["scenario_library"] = str(LIB)
    return build_env(cfg, fisica="bicicleta", seed=0, **extra)


@needs_lib
def test_el_premio_no_usa_el_camino_guia():
    a, b = _env(), _env(w_progress=0.0)
    assert a.unwrapped.w_ref_progress == 0.0 and a.unwrapped.w_progress == 3.0
    a.reset(seed=3)
    b.reset(seed=3)
    assert a.unwrapped._scenario_idx == b.unwrapped._scenario_idx
    d = a.unwrapped._prev_dpos
    for _ in range(30):
        orden = np.array([1.0, 0.3], dtype=np.float32)
        _, ra, ta, _, ia = a.step(orden)
        _, rb, tb, _, ib = b.step(orden)
        # lo unico que anade el premio nuevo es 3 x lo que se ha acercado a la meta en linea recta
        assert np.isclose(ra - rb, 3.0 * (d - ia["dpos"]), atol=1e-9)
        assert ia["ref_idx"] == 0  # el camino guia ni se mira
        d = ia["dpos"]
        if ta or tb:
            break
    # la configuracion de siempre sigue premiando el camino guia
    c = _env("train_lat_mj_c6").unwrapped
    assert c.w_ref_progress == 3.0 and c.w_progress == 0.0


@needs_lib
def test_salidas_conduciendo_al_azar_desde_la_meta():
    from entrenar import Repetir, salida_desde_meta

    env = Repetir(_env(), 5)
    b = env.unwrapped
    b.set_curriculum(1.0, 1.0)
    b._frontier_p = 1.0  # como en el conductor con --salidas meta: el camino guia no elige la salida
    rng = np.random.default_rng(0)
    dist, n_none = [], 0
    for _ in range(80):
        sem = salida_desde_meta(env, rng)
        if sem is None:
            n_none += 1
            continue
        i, pose = sem
        env.reset(options={"scenario": i, "start": pose})
        assert b._scenario_idx == i and np.allclose(b._state[:3], pose) and b._state[3] == 0.0
        assert not check_footprint_collision(*pose, b.params)[0]  # no se sale ya chocado
        d = pose_errors(pose, b._goal)[0]
        assert d >= 0.5
        dist.append(d)
        # el episodio se puede conducir con normalidad
        _, r, term, trunc, info = env.step(np.array([0.5, 0.0], dtype=np.float32))
        assert np.isfinite(r)
    assert len(dist) >= 30 and max(dist) > 2.0 and len({round(x, 3) for x in dist}) > 20
    # la otra mitad de los episodios sigue saliendo de la salida de la biblioteca
    env.reset()
    assert np.allclose(b._state[:3], b._library.get(b._scenario_idx)[1]) and b._at_frontier
