"""Pruebas del experimento 20: el vehiculo en MuJoCo y su encaje en el entorno."""
import math

import numpy as np
import pytest

pytest.importorskip("mujoco")

from headland_rl.envs.fisica_mujoco import FisicaMuJoCo, Terreno, sample_terreno  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import VehicleParams  # noqa: E402


def test_recta_giro_y_pendiente():
    """En recta alcanza la velocidad pedida sin desviarse; en un giro estacionario el radio queda cerca del de
    bicicleta (algo mayor: las ruedas deslizan); parado en una pendiente no se mueve."""
    v = VehicleParams()
    f = FisicaMuJoCo(v, Terreno(), 0.1)
    f.reset(np.array([1.0, 2.0, 0.0, 0.0, 0.0]))
    for _ in range(60):
        s = f.mover(0.83, 0.0, v.tau_v, v.tau_delta)
    assert abs(s[3] - 0.83) < 0.02 and abs(s[1] - 2.0) < 0.01 and 4.0 < s[0] - 1.0 < 5.0
    assert abs(f.velocidad_real() - s[3]) < 0.02
    d = math.radians(25.0)
    tray = np.array([f.mover(0.83, d, v.tau_v, v.tau_delta) for _ in range(200)])[100:]
    w = (np.unwrap(tray[:, 2])[-1] - np.unwrap(tray[:, 2])[0]) / (0.1 * (len(tray) - 1))
    radio = np.hypot(np.diff(tray[:, 0]), np.diff(tray[:, 1])).mean() / 0.1 / w
    assert v.L / math.tan(d) * 0.97 < radio < v.L / math.tan(d) * 1.12
    assert abs(math.degrees(tray[-1, 4]) - 25.0) < 2.0

    f = FisicaMuJoCo(v, Terreno(mu=0.5, pendiente_deg=8.0, dir_deg=90.0), 0.1)
    f.reset(np.array([0.0, 0.0, 0.3, 0.0, 0.0]))
    for _ in range(50):
        s = f.mover(0.0, 0.0, v.tau_v, v.tau_delta)
    assert np.hypot(s[0], s[1]) < 0.01 and abs(s[2] - 0.3) < 0.01


def test_el_estado_inicial_se_respeta_y_la_direccion_es_ackermann():
    v = VehicleParams()
    f = FisicaMuJoCo(v, Terreno(), 0.1)
    s0 = np.array([3.0, -1.0, 2.0, 0.0, 0.3])
    f.reset(s0)
    assert np.allclose(f.estado(), s0, atol=1e-6)
    dl, dr = f._ackermann(0.3)
    assert dl > 0.3 > dr > 0  # girando a izquierdas, la rueda izquierda (interior) gira mas


def test_terreno_por_nivel():
    rng = np.random.default_rng(0)
    assert sample_terreno(rng, 0.0) == Terreno()
    t1 = [sample_terreno(rng, 1.0) for _ in range(200)]
    t2 = [sample_terreno(rng, 2.0) for _ in range(200)]
    assert all(0.5 <= t.mu <= 0.9 and 0.0 <= t.pendiente_deg <= 6.0 for t in t1)
    assert all(0.3 <= t.mu <= 0.6 and 4.0 <= t.pendiente_deg <= 10.0 for t in t2)


def test_entorno_con_mujoco_se_parece_al_de_siempre_en_firme():
    """El mismo episodio con las mismas ordenes: en suelo firme la otra fisica acaba cerca del modelo de bicicleta
    (decimetros, no metros), el terreno sale de la semilla y el cambio de marcha funciona igual."""
    a = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500)
    b = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500, fisica="mujoco")
    c = HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500, fisica="mujoco", terreno_level=1.0)
    for e in (a, b, c):
        _, info = e.reset(seed=11)
    assert "terreno" not in a.reset(seed=11)[1] and b.terreno == Terreno() and c.terreno.mu < 1.0
    t1 = c.terreno
    c.reset(seed=11)
    assert c.terreno == t1  # mismo episodio, mismo terreno
    b.reset(seed=11)
    assert np.allclose(a._state, b._state, atol=1e-6)
    ordenes = [(0.6, 0.2)] * 25 + [(-0.4, -0.3)] * 40
    for o in ordenes:
        for e in (a, b):
            e.step(np.array(o))
    assert a._gear == b._gear == -1 and a._n_switches == b._n_switches == 1
    assert np.hypot(*(a._state[:2] - b._state[:2])) < 0.35 and abs(a._state[2] - b._state[2]) < 0.25
    assert np.hypot(*(a._state[:2] - b._state[:2])) > 1e-4  # pero no es la misma fisica
