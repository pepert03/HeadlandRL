"""Experimento 16, parte B: la correccion con base aprendida y la familia de perturbaciones de entrenamiento."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
sys.path.insert(0, str(ROOT / "experiments/16_modelo_hibrido"))

from base import Base, residuos_del_filtro  # noqa: E402
from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402
from simulador import SimLote  # noqa: E402


def _acciones(rng, n):
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


def _env_y_filtro(seed, reservada, n=150, ruido=None):
    from identificador import FiltroVehiculo

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    env.reset(seed=seed, options={"reservada": reservada})
    pf = FiltroVehiculo(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=64, ruido=ruido)
    rng = np.random.default_rng(seed)
    for a in _acciones(rng, n):
        s0, g0 = b._state.copy(), b._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observar(s0, g0, a, b._state.copy())
        if term or trunc:
            break
    return env, b, pf


def test_sin_red_es_la_correccion_de_hoy():
    """Sin red, la regresion de posicion y la de rumbo dan los mismos 7 coeficientes que FiltroVehiculo."""
    from headland_rl.envs.reservada import ReservedDynamics

    rs = ReservedDynamics(steer_offset_deg=1.5, speed_gain=0.12, drift_mps=0.04, drift_dir_deg=40.0)
    _, b, pf = _env_y_filtro(3, rs)
    base = Base.solo_mano(b.dt, b.fixed_vehicle.v_max)
    post = base.posterior(*residuos_del_filtro(pf))
    w, Ap, Ar = pf._residuo_post()
    assert np.allclose(post["pos"][0], w[:4], rtol=1e-6, atol=1e-9) and np.allclose(post["pos"][1], Ap, rtol=1e-6)
    assert np.allclose(post["rumbo"][0], w[4:], rtol=1e-6, atol=1e-9) and np.allclose(post["rumbo"][1], Ar, rtol=1e-6)
    assert len(post["v"][0]) == 0 and len(post["d"][0]) == 0
    W = base.muestras(post, 3, np.random.default_rng(0))
    assert np.allclose(W["pos"][0], w[:4]) and not np.allclose(W["pos"][1], W["pos"][2])
    # sin pasos vistos: la distribucion a priori
    assert not base.posterior(None, None, None)["pos"][0].any()
    # con ruido de sensores declarado, el filtro ensancha su tolerancia y la regresion nueva tiene que hacer lo mismo
    from base import varianza_del_ruido
    from headland_rl.envs.reservada import NOMINAL_SENSOR

    _, b, pf = _env_y_filtro(3, rs, ruido=NOMINAL_SENSOR.as_tuple_si())
    post = base.posterior(*residuos_del_filtro(pf), var_extra=varianza_del_ruido(pf))
    w, Ap, Ar = pf._residuo_post()
    assert np.allclose(post["pos"][0], w[:4], rtol=1e-6, atol=1e-9) and np.allclose(post["pos"][1], Ap, rtol=1e-6)
    assert np.allclose(post["rumbo"][0], w[4:], rtol=1e-6, atol=1e-9) and np.allclose(post["rumbo"][1], Ar, rtol=1e-6)
    sin = base.posterior(*residuos_del_filtro(pf))
    assert not np.allclose(sin["pos"][1], Ap, rtol=1e-3)  # sin la varianza del ruido NO coincide: era el fallo


def test_gancho_sin_red_mueve_como_la_correccion_de_hoy():
    """Dentro de SimLote, la correccion aplicada por el gancho (sin red) da el mismo movimiento que `sim.res`."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    env.reset(seed=6)
    rng = np.random.default_rng(6)
    w = rng.normal(0, 0.05, 7)
    acc = _acciones(rng, 80)
    un = {k: np.zeros(1) for k in ("slope_bias_mps", "slip_long", "understeer", "backlash_deg", "lag_speed_gain",
                                   "deadband_mps", "delay_steps")}
    base = Base.solo_mano(b.dt, b.fixed_vehicle.v_max)

    def correr(con_gancho):
        sim = SimLote(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        if con_gancho:
            sim.gancho = base.gancho({"pos": w[None, :4], "rumbo": w[None, 4:], "v": np.zeros((1, 0)),
                                      "d": np.zeros((1, 0))})
        else:
            sim.res = w
        sim.cargar(1, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, un=un)
        for a in acc:
            sim.paso(a[None])
        return np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])

    assert np.allclose(correr(True), correr(False), atol=1e-10)


def test_familia_los_residuos_anotados_son_lo_que_ocurre():
    """La familia de entrenamiento anota como residuo justo la diferencia entre lo que ocurre y la fisica: una
    correccion que conociera esos residuos dejaria la fisica intacta. Se comprueba el tamano y que no son nulos."""
    from familia import Familia, generar

    class _Pol:  # politica minima con la forma de las de SB3
        class policy:  # noqa: N801
            @staticmethod
            def state_dict():
                import torch

                g = torch.Generator().manual_seed(0)
                return {"mlp_extractor.policy_net.0.weight": torch.randn(64, 19, generator=g) * 0.3,
                        "mlp_extractor.policy_net.0.bias": torch.zeros(64),
                        "mlp_extractor.policy_net.2.weight": torch.randn(64, 64, generator=g) * 0.3,
                        "mlp_extractor.policy_net.2.bias": torch.zeros(64),
                        "action_net.weight": torch.randn(2, 64, generator=g) * 0.3,
                        "action_net.bias": torch.tensor([0.6, 0.0])}

    d = generar(2, 16, 120, 1, [_Pol])
    n = len(d["M"])
    assert n > 0 and d["za"].shape == (n, 120, 7) and d["zk"].shape == (n, 120, 4) and d["Y"].shape == (n, 120, 5)
    Y = d["Y"][d["M"]]
    assert np.isfinite(Y).all() and (Y.std(0) > 0).all()
    # tamanos razonables: centimetros y decimas de grado por paso, no metros
    assert np.abs(Y[:, 2:4]).max() < 0.05 and np.abs(Y[:, 4]).max() < 0.05 and np.abs(Y[:, 0]).max() < 0.5
    fam = Familia(8, np.random.default_rng(0), 0.83)
    assert fam.kd_out.min() >= 0.5 and np.abs(fam.g_d).max() <= 0.2


ALUMNO = ROOT / "runs/F_pert/seed_0/student_best.pt"


def test_planificador_con_base(monkeypatch):
    """El planificador imagina con la correccion de base aprendida (aqui, una red al azar): cada vehiculo imaginado
    lleva sus coeficientes, la correccion de siempre queda sustituida y el episodio avanza sin errores."""
    import pytest

    if not ALUMNO.exists():
        pytest.skip("sin el alumno F_pert entrenado")
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    rng, k = np.random.default_rng(0), 3
    pesos = {"K1": rng.normal(0, 0.5, (4, 8)), "k1": np.zeros(8), "K2": rng.normal(0, 0.5, (8, k)), "k2": np.zeros(k),
             "A1": rng.normal(0, 0.5, (7, 8)), "a1": np.zeros(8), "A2": rng.normal(0, 0.5, (8, k)), "a2": np.zeros(k),
             "prior_pos": np.full(2 * k, 400.0), "prior_rumbo": np.full(k, 3000.0),
             "prior_v": np.full(7 + k, 1e4), "prior_d": np.full(7 + k, 1e4)}
    rel = Path("runs/modelo16/_prueba_base.npz")
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / rel, **pesos)
    try:
        env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5)
        pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:modelo=filtro:"
                                       f"mu_pol=filtro:hipotesis=2:residuo=1:base={rel.as_posix()}")
        obs, _ = env.reset(seed=7)
        for t in range(45):
            obs, _, term, trunc, _ = env.step(pol(obs))
            if t == 4:  # antes de 20 pasos no se corrige nada
                assert not any(w.any() for h in pol.hip for w in h["wb"].values())
            if term or trunc:
                break
        assert pol.res is None and all("wb" in h and "res" not in h for h in pol.hip)
        assert pol.hip[0]["wb"]["pos"].shape == (4 + 2 * k,) and pol.hip[0]["wb"]["v"].shape == (7 + k,)
        se_movio = np.abs(np.asarray(pol.pf.h["v1"])).max() > 0.05
        assert len(pol.pf.acc) < 20 or not se_movio or any(w.any() for w in pol.hip[0]["wb"].values())
        assert se_movio  # si se queda parado, la prueba no comprueba nada
    finally:
        (ROOT / rel).unlink()


def test_reservada_como_gancho_es_la_del_simulador():
    """La dinamica reservada escrita como gancho (la que usa predecir.py para medir) mueve el vehiculo igual que
    la del simulador interno con `rv`, que a su vez reproduce el entorno (tests/test_rollout.py)."""
    from familia import Reservada
    from headland_rl.envs.reservada import ReservedDynamics

    rs = ReservedDynamics(steer_offset_deg=-2.0, steer_rate_deg_s=25.0, steer_asym=-0.2, speed_gain=0.15,
                          drift_mps=0.05, drift_dir_deg=200.0)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    env.reset(seed=9)
    rng = np.random.default_rng(9)
    acc = _acciones(rng, 120)
    un = {k: np.zeros(1) for k in ("slope_bias_mps", "understeer", "lag_speed_gain", "deadband_mps", "delay_steps")}
    un["slip_long"], un["backlash_deg"] = np.full(1, 0.1), np.full(1, 1.0)

    def correr(con_gancho):
        sim = SimLote(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        if con_gancho:
            sim.gancho = Reservada(1, np.random.default_rng(0), b.fixed_vehicle.v_max, fijas=[rs])
        sim.cargar(1, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, un=un,
                   rv=None if con_gancho else rs.as_dict())
        for a in acc:
            sim.paso(a[None])
        return np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]]), sim

    (a, sim_a), (c, _) = correr(True), correr(False)
    assert np.allclose(a, c, atol=1e-10), (a, c)
    d = sim_a.gancho.datos()
    assert d["Y"].shape[2] == 5 and np.isfinite(d["Y"]).all() and np.abs(d["Y"][0, :, 1]).max() > 0
    assert not d["Y"][0, :, 0].any()  # la reservada no toca la respuesta de la velocidad


def test_simlote_error_de_posicion_supuesto():
    """Parte D: con un error de posicion supuesto por copia, cada copia esta en (medido - error), las politicas
    ven la posicion medida y, con las mismas ordenes, el movimiento es el mismo desplazado."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    b = env.unwrapped
    sesgo = np.array([[0.0, 0.0], [0.01, -0.006], [-0.01, 0.006]])
    mejor = 0
    for seed in range(6):  # algun escenario empieza tan justo que un centimetro ya es chocar: se prueban varios
        env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        sim = SimLote(b.params, b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.cargar(3, b._state, b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches, sesgo=sesgo)
        assert np.allclose(sim.x, b._state[0] - sesgo[:, 0]) and np.allclose(sim.y, b._state[1] - sesgo[:, 1])
        o = sim.obs()
        assert np.allclose(o[:, 0], b._state[0]) and np.allclose(o[:, 1], b._state[1])  # todas miden lo mismo
        assert np.allclose(o[:, 6], sim.goal[0] - b._state[0])
        n = 0
        for a in _acciones(rng, 30):
            sim.paso(np.tile(a, (3, 1)))
            if (sim.fin != 0).any():  # una copia desplazada puede chocar donde otra no: es lo que se busca
                break
            n += 1
            assert np.allclose(sim.x[1:] + sesgo[1:, 0], sim.x[0]) and np.allclose(sim.y[1:] + sesgo[1:, 1], sim.y[0])
            assert np.allclose(sim.th, sim.th[0])
        mejor = max(mejor, n)
    assert mejor >= 10


def test_planificador_con_error_de_gps_declarado(monkeypatch):
    """Parte D: con gps_pos y gps_ret declarados, los vehiculos imaginados llevan errores de posicion por parejas
    opuestas (el primero, ninguno) y la imaginacion parte de la pose adelantada."""
    import pytest

    if not ALUMNO.exists():
        pytest.skip("sin el alumno F_pert entrenado")
    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.reservada import NOMINAL_GPS

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5, gps_level=1.0, sensor_level=1.0)
    pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:modelo=filtro:"
                                   f"mu_pol=filtro:hipotesis=4:residuo=1:sens=1:gps_pos=1:gps_ret=1")
    assert pol.gps_sigma == NOMINAL_GPS.bias_std and pol.gps_ret == NOMINAL_GPS.delay_steps
    b = env.unwrapped
    obs, _ = env.reset(seed=8)
    for _ in range(12):
        obs, _, term, trunc, _ = env.step(pol(obs))
        if term or trunc:
            break
    sg = np.array([h["sesgo"] for h in pol.hip])
    assert sg.shape == (5, 2) and not sg[0].any() and np.allclose(sg[1], -sg[3]) and np.allclose(sg[2], -sg[4])
    assert 0.0 < np.abs(sg[1:]).max() < 6 * NOMINAL_GPS.bias_std
    med, ini = b.estado_medido(), pol._estado_inicial(pol.hip[0])
    avance = np.hypot(ini[0] - med[0], ini[1] - med[1])
    assert np.isclose(avance, abs(med[3]) * b.dt * NOMINAL_GPS.delay_steps, atol=1e-9) and np.allclose(ini[3:], med[3:])
