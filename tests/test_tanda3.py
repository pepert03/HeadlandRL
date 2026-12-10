"""Tercera tanda del 17 de noviembre: residuo cinematico autosupervisado y red destilada con memoria."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
sys.path.insert(0, str(ROOT / "experiments/12_destilado"))

from identificador import FiltroVehiculo  # noqa: E402
from simulador import SimLote  # noqa: E402

from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.reservada import ReservedDynamics  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402

CAMPO = CropParams(headland_width=1e3, crop_depth=1e3, x_margin=1e3, row_spacing=1e2, row_width=0.0)


def _conducir(res: ReservedDynamics, seed: int = 0):
    """Conduce 26 s en campo abierto con una dinamica que el filtro no conoce. Devuelve el residuo aprendido a
    los 20 s y el error (m) al predecir en lazo abierto los 6 s siguientes, sin y con el."""
    env = NormalizedActions(HeadlandTurnEnv(dt=0.1, max_steps=10**6))
    b = env.unwrapped
    p = EpisodeParams(vehicle=VehicleParams(), crop=CAMPO)
    env.reset(seed=seed, options={"params": p, "start": [0.0, 50.0, 1.0], "reservada": res})
    pf = FiltroVehiculo(0.1, 0.83, 0.5, n=128, semilla=seed)
    rng = np.random.default_rng(seed)
    a, estados, acciones = np.zeros(2), [b._state.copy()], []
    for k in range(260):
        if k % 20 == 0:
            a = np.array([rng.uniform(0.3, 1.0), rng.uniform(-0.8, 0.8)])
        s0, g0 = b.estado_medido(), int(b._gear)
        env.step(a)
        pf.observar(s0, g0, a, b.estado_medido())
        estados.append(b._state.copy())
        acciones.append(a.copy())
        if k % 5 == 4:
            pf.rejuvenecer()
        if k == 199:
            w, hip, e199, g199 = pf.residuo(), pf.hipotesis(1)[0], b._state.copy(), int(b._gear)
    err = []
    for r in (None, w):
        sim = SimLote(p, 0.1, 10**6, 0.3, 0.17)
        un = {c: np.array([float(hip[c])]) for c in hip if c not in ("L", "delta_max", "tau_v", "tau_delta", "holgura")}
        veh = {c: np.array([float(hip[c])]) for c in ("L", "delta_max", "tau_v", "tau_delta")}
        sim.cargar(1, e199, g199, 0.0, 10.0, 0, un=un, ordenes=np.array(acciones[197:200]),
                   holgura=np.array([hip["holgura"]]), veh=veh)
        sim.res = r
        for k in range(200, 260):
            sim.paso(np.array([acciones[k]]))
        err.append(math.hypot(sim.x[0] - estados[260][0], sim.y[0] - estados[260][1]))
    return w, err


def test_residuo_no_inventa_nada_si_el_modelo_ya_explica_el_movimiento():
    w, (sin, con) = _conducir(ReservedDynamics())
    assert np.abs(w).max() < 0.01 and con < 0.05 and sin < 0.05


def test_residuo_aprende_lo_que_el_filtro_no_conoce():
    # el vehiculo avanza un 12 % mas de lo que marcan las ruedas: el filtro no tiene como explicarlo
    w, (sin, con) = _conducir(ReservedDynamics(speed_gain=0.12))
    assert 0.08 < w[0] < 0.14
    assert sin > 0.2 and con < sin / 5  # la prediccion a 6 s mejora mas de cinco veces
    # ruedas descentradas: el vehiculo gira aunque el volante este recto
    w, (sin, con) = _conducir(ReservedDynamics(steer_offset_deg=1.5))
    assert w[4] + w[6] > 0.008 and con < sin / 3


def test_residuo_con_poca_historia_es_cero():
    pf = FiltroVehiculo(0.1, 0.83, 0.5, n=16)
    assert np.array_equal(pf.residuo(), np.zeros(7))


def test_ventanas_de_la_red_con_memoria_como_las_del_entorno():
    """El historial reconstruido de los datos es el que el entorno da a la red al conducir (HistoryObs)."""
    import memoria

    from headland_rl.adaptation import BASE_DIM, HistoryObs

    env = HistoryObs(NormalizedActions(HeadlandTurnEnv(dt=0.1, privileged=True)), 32)
    rng = np.random.default_rng(0)
    filas, t, vistas = [], [], []
    for ep in range(2):
        obs, _ = env.reset(seed=ep)
        for k in range(45):
            a = rng.uniform(-1, 1, 2).astype(np.float32)
            vistas.append(memoria.historial_de_obs(obs, 32).copy())
            filas.append(np.concatenate([obs[:BASE_DIM], a]))
            t.append(k)
            obs, *_ = env.step(a)
    filas, t = np.array(filas, np.float32), np.array(t)
    rec = memoria.ventanas(filas, t, np.arange(len(t)), 32)
    assert np.allclose(rec, np.array(vistas), atol=1e-6)
    red = memoria.RedMemoria(32, 16, (32,))
    a = red.actuar(np.zeros(19, np.float32), rec[10])
    assert a.shape == (2,) and np.all(np.abs(a) <= 1.0)
