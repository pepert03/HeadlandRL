"""Examen de robustez (17 nov 2026): semilla, biblioteca, giro a izquierdas, dinamica reservada, sensores,
seguir por la calle y recorte del vector privilegiado."""
from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from headland_rl.config import build_env, load_config
from headland_rl.envs.headland_env import HeadlandTurnEnv
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams
from headland_rl.envs.reservada import NOMINAL_SENSOR, ReservedDynamics, SensorNoise, sample_reserved
from headland_rl.envs.unmodeled import UnmodeledDynamics

LIB = ROOT / "data/libraries/joint_v1.npz"
needs_lib = pytest.mark.skipif(not LIB.exists(), reason="falta la biblioteca de escenarios")


def _reflejo(s: np.ndarray) -> np.ndarray:
    """Estado (x, y, th, v, delta) visto en el espejo x -> -x."""
    x, y, th, v, d = s
    return np.array([-x, y, math.atan2(math.sin(math.pi - th), math.cos(math.pi - th)), v, -d])


@needs_lib
def test_build_env_usa_la_semilla():
    cfg = load_config(str(ROOT / "configs/train_D.yaml"))

    def escenarios(seed):
        env = build_env(cfg, seed)
        out = []
        for _ in range(5):
            env.reset()
            out.append(env.unwrapped._scenario_idx)
        return out

    assert escenarios(7) == escenarios(7)
    assert escenarios(7) != escenarios(8)


@needs_lib
def test_escenario_fijo_y_escenarios_apartados():
    cfg = load_config(str(ROOT / "configs/train_D.yaml"))
    fuera = list(range(0, 1936, 2))
    env = build_env(cfg, 0, library_exclude=fuera)
    vistos = set()
    for _ in range(40):
        env.reset()
        vistos.add(env.unwrapped._scenario_idx)
    assert vistos and all(i % 2 == 1 for i in vistos)  # nunca sortea un escenario apartado
    env.reset(options={"scenario": 10})  # pero se puede pedir uno concreto (validacion)
    assert env.unwrapped._scenario_idx == 10
    a, _ = env.reset(seed=3, options={"scenario": 10})
    b, _ = env.reset(seed=3, options={"scenario": 10})
    assert np.array_equal(a, b)


def _par(un: UnmodeledDynamics, res_a: ReservedDynamics, res_b: ReservedDynamics):
    """Dos entornos en campo abierto: A en el marco simulado y B en su reflejo, con el estado interno reflejado."""
    campo = CropParams(headland_width=1e3, crop_depth=1e3, x_margin=1e3, row_spacing=1e2, row_width=0.0)
    envs = []
    for res in (res_a, res_b):
        e = HeadlandTurnEnv(dt=0.1, max_steps=10**6)
        e.reset(seed=1, options={"params": EpisodeParams(vehicle=VehicleParams(), crop=campo),
                                 "start": [0.0, 5.0, 1.0], "unmodeled": un, "reservada": res})
        envs.append(e)
    return envs


def _equivariante(un, res_a, res_b, pasos=120) -> float:
    """Mayor diferencia entre el reflejo de la trayectoria de A y la trayectoria de B con las ordenes reflejadas."""
    a, b = _par(un, res_a, res_b)
    b._state = _reflejo(a._state)
    rng = np.random.default_rng(0)
    peor = 0.0
    for k in range(pasos):
        v = float(rng.uniform(-0.5, 0.83)) if k % 25 == 0 else v  # noqa: F821 (se define en k = 0)
        d = float(rng.uniform(-0.45, 0.45))
        a._mover(v, d)
        b._mover(v, -d)
        dif = _reflejo(a._state) - b._state
        dif[2] = math.atan2(math.sin(dif[2]), math.cos(dif[2]))
        peor = max(peor, float(np.abs(dif).max()))
    return peor


def test_la_dinamica_es_simetrica_en_el_espejo():
    """Base del giro a izquierdas: reflejar el estado y el volante da la trayectoria reflejada. Vale para la
    dinamica del simulador y para la no modelada; para los efectos reservados con signo, solo si se cambian
    de lado (ReservedDynamics.mirrored)."""
    un = UnmodeledDynamics(slip_long=0.2, understeer=0.2, backlash_deg=2.0, lag_speed_gain=0.5, deadband_mps=0.05,
                           delay_steps=2)
    assert _equivariante(un, ReservedDynamics(), ReservedDynamics()) < 1e-9
    res = ReservedDynamics(steer_offset_deg=1.5, steer_rate_deg_s=30.0, steer_asym=0.15, speed_gain=0.1,
                           drift_mps=0.04, drift_dir_deg=20.0)
    assert _equivariante(un, res, res.mirrored()) < 1e-9
    assert _equivariante(un, res, res) > 1e-2  # sin cambiar de lado, no


def test_mirror_cambia_de_lado_la_dinamica_reservada():
    res = ReservedDynamics(steer_offset_deg=1.5, steer_asym=-0.1, drift_mps=0.03, drift_dir_deg=30.0)
    env = HeadlandTurnEnv(dt=0.1)
    _, info = env.reset(seed=0, options={"reservada": res, "mirror": True})
    r = env.unwrapped.reservada
    assert (r.steer_offset_deg, r.steer_asym, r.drift_dir_deg) == (-1.5, 0.1, 150.0)
    assert info["mirror"] and info["reservada"]["steer_offset_deg"] == -1.5
    x, y, th, v, d = env.estado_mundo()
    assert (x, th) == (-env._state[0], pytest.approx(math.pi - env._state[2]))
    _, info = env.reset(seed=0, options={"reservada": res})
    assert env.unwrapped.reservada == res and "mirror" not in info


def test_dinamica_reservada_apagada_no_cambia_nada_y_encendida_si():
    def recorrido(res):
        env = HeadlandTurnEnv(dt=0.1)
        env.reset(seed=0, options={"reservada": res})
        for k in range(60):
            env.step(np.array([0.6, 0.45 if k < 30 else -0.45]))  # volante casi al tope (26 grados)
        return env._state.copy()

    base = recorrido(None)
    assert np.array_equal(base, recorrido(ReservedDynamics()))
    for campo, valor in [("steer_offset_deg", 2.0), ("steer_rate_deg_s", 25.0), ("steer_asym", 0.2),
                         ("speed_gain", 0.15), ("drift_mps", 0.05), ("yaw_noise_dps", 2.0)]:
        assert np.abs(recorrido(ReservedDynamics(**{campo: valor})) - base).max() > 1e-3, campo


def test_muestreo_reservado_por_nivel_y_sin_alterar_el_resto():
    rng = np.random.default_rng(0)
    assert not sample_reserved(rng, 0.0).active()
    for _ in range(50):
        r = sample_reserved(rng, 0.5)
        assert r.active()
        assert abs(r.steer_offset_deg) <= 1.0 and 0 <= r.speed_gain <= 0.075
        assert r.steer_rate_deg_s == 0 or 42.5 <= r.steer_rate_deg_s <= 60.0
    # activar la dinamica reservada o los sensores no cambia la dinamica no modelada que sale de la semilla
    a = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0)
    b = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0, reservada_level=1.0, sensor_level=1.0)
    a.reset(seed=11)
    b.reset(seed=11)
    assert a.unmodeled == b.unmodeled and b.reservada.active() and b.sensor == NOMINAL_SENSOR


def test_nivel_de_ruido_de_sensores_sorteado_en_cada_episodio():
    # experimento 31: con `sensor_rango` el nivel cambia en cada reset, dentro del rango; el escenario y la
    # dinamica no modelada que salen de la semilla no cambian
    a = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0)
    b = HeadlandTurnEnv(dt=0.1, unmodeled_level=1.0, sensor_rango=(0.0, 2.0))
    niveles = []
    for s in range(30):
        a.reset(seed=s)
        b.reset(seed=s)
        assert a.unmodeled == b.unmodeled and np.array_equal(a._state, b._state)
        k = b.sensor.pos_std / NOMINAL_SENSOR.pos_std
        assert 0.0 <= k <= 2.0 and math.isclose(b.sensor.theta_std_deg, k * NOMINAL_SENSOR.theta_std_deg)
        assert math.isclose(b.sensor.v_std, k * NOMINAL_SENSOR.v_std)
        niveles.append(k)
    assert min(niveles) < 0.5 and max(niveles) > 1.5 and len(set(niveles)) == 30
    assert not a.sensor.active()  # sin `sensor_rango`, como siempre
    # lo que se pide para un episodio concreto manda sobre el sorteo
    b.reset(seed=3, options={"sensor": None})
    assert not b.sensor.active()
    # la configuracion del experimento 31 lo activa y el examen lo anula
    cfg = load_config(str(ROOT / "configs/train_lat_mj_c6s.yaml"))
    assert cfg["sensor_rango"] == [0.0, 2.0]
    cfg["scenario_library"] = None  # la biblioteca no hace falta para esto
    e = build_env(cfg, fisica="bicicleta").unwrapped
    assert e.sensor_rango == (0.0, 2.0)
    e = build_env(cfg, fisica="bicicleta", sensor_rango=None, sensor_level=1.0).unwrapped
    e.reset(seed=0)
    assert e.sensor == NOMINAL_SENSOR


def test_ruido_de_sensores_afecta_a_lo_medido_no_al_movimiento():
    def correr(sensor):
        env = HeadlandTurnEnv(dt=0.1)
        obs, _ = env.reset(seed=5, options={"sensor": sensor})
        med = [env.estado_medido()]
        for _ in range(40):
            obs, *_ = env.step(np.array([0.7, 0.2]))
            med.append(env.estado_medido())
        return env._state.copy(), np.array(med), obs

    real0, med0, obs0 = correr(None)
    real1, med1, obs1 = correr(NOMINAL_SENSOR)
    assert np.array_equal(real0, real1)  # mismas ordenes, mismo movimiento
    assert np.array_equal(med0[-1], real0)  # sin ruido, lo medido es el estado
    err = med1 - med0
    assert 0.005 < err[:, 0].std() < 0.05 and 0.005 < err[:, 3].std() < 0.05
    assert not np.allclose(obs0[:2], obs1[:2])  # la politica ve la medida
    assert np.array_equal(correr(NOMINAL_SENSOR)[1], med1)  # y el ruido es reproducible con la semilla
    assert SensorNoise().active() is False and NOMINAL_SENSOR.scaled(2.0).pos_std == pytest.approx(0.04)


def test_seguir_por_la_calle():
    def llegada(spacing, dx, dth_deg):
        env = HeadlandTurnEnv(dt=0.1)
        p = EpisodeParams(vehicle=VehicleParams(), crop=CropParams(row_spacing=spacing))
        g = np.array([spacing, 0.0, -math.pi / 2])
        env.reset(seed=0, options={"params": p, "start": [g[0] + dx, 0.2, g[2] + math.radians(dth_deg)]})
        return env.continuar_en_calle(3.0)

    bien = llegada(3.0, 0.0, 0.0)
    assert bien["ok"] and bien["avance"] >= 3.0 and bien["holgura"] > 0.5
    assert llegada(3.0, 0.2, 8.0)["ok"]  # calle ancha: llegar algo torcido se corrige
    mal = llegada(1.9, 0.0, 10.0)  # calle de 1,9 m (8,5 cm por lado): 10 grados torcido es chocar
    assert not mal["ok"] and mal["motivo"] == "vine_row"


def test_vector_privilegiado_con_y_sin_recorte():
    p = EpisodeParams(vehicle=replace(VehicleParams(), L=2.3), crop=CropParams())  # batalla fuera de [1.4, 2.0]
    con = HeadlandTurnEnv(privileged=True)
    sin = HeadlandTurnEnv(privileged=True, clip_privileged=False)
    a, _ = con.reset(seed=0, options={"params": p})
    b, _ = sin.reset(seed=0, options={"params": p})
    assert a[12 + 3] == pytest.approx(1.0) and b[12 + 3] == pytest.approx(1.5)


def test_resumen_del_examen_con_limite_de_tramos_y_calle():
    import evaluate_regimes as ev

    base = dict(regime="id", collided=0, timeout=0, dpos=0.1, dtheta_deg=1.0, time_s=20.0, path_len=10.0,
                min_row_dist=0.3, smooth_v=0.0, smooth_delta_deg=0.0, steer_usage=0.5)
    rows = [dict(base, feasible=1, success=1, segments=3, success_calle=1),
            dict(base, feasible=1, success=1, segments=7, success_calle=0),
            dict(base, feasible=1, success=0, segments=3, success_calle=0, collided=1),
            dict(base, feasible=0, success=1, segments=9, success_calle=1)]
    s = ev.summarize(rows)["id"]
    assert s["success_rate_feasible"] == pytest.approx(2 / 3)
    assert s["success_rate_feasible_seg5"] == pytest.approx(1 / 3)
    assert s["success_in_infeasible"] == 1
    assert s["success_calle_rate_feasible"] == pytest.approx(1 / 3)
    assert "siguiendo por la calle" in ev.to_markdown({"id": s}, "m", "e")
