"""El simulador interno del rollout (experiments/10_rollout) reproduce el entorno paso a paso."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.envs.headland_env import HeadlandTurnEnv  # noqa: E402
from headland_rl.envs.wrappers import NormalizedActions  # noqa: E402
from simulador import CHOQUE, EXITO, VIVO, Actores, SimLote  # noqa: E402


def _acciones(rng, n):
    """Ordenes suaves por tramos, con marcha atras, para recorrer la cabecera y chocar a veces."""
    a = np.repeat(rng.uniform(-1, 1, (n // 15 + 1, 2)), 15, axis=0)[:n]
    return np.clip(a + rng.normal(0, 0.1, a.shape), -1, 1)


@pytest.mark.parametrize("seed", range(8))
def test_simlote_reproduce_el_entorno(seed):
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    # unos pasos antes de copiar el estado, para no partir siempre del reposo
    for a in _acciones(rng, 7):
        env.step(a)
    sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
    base._min_row_dist = math.inf  # la holgura del simulador cuenta desde que se copia el estado
    for a in _acciones(rng, 400):
        assert np.allclose(sim.obs()[0], base._get_obs()[:12], atol=1e-5)
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (3, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (st, base._state)
        assert sim.gear[0] == base._gear and sim.nsw[0] == base._n_switches
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.fila[0], info["min_row_dist"], abs_tol=1e-9)
        fin = sim.fin[0]
        assert (fin == EXITO) == bool(info["success"])
        assert (fin == CHOQUE) == bool(info["collided"])
        if term or trunc:
            assert fin != VIVO
            break
        assert fin == VIVO


@pytest.mark.parametrize("seed", range(8))
def test_simlote_con_dinamica_no_modelada(seed):
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(100 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8)
    if seed == 0:  # todas a la vez
        un = UnmodeledDynamics(slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
                               lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    enviadas = []
    for a in _acciones(rng, 9):
        env.step(a)
        enviadas.append(a)
    sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(2, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(2, float(v)) for k, v in un.as_dict().items()}, ordenes=np.array(enviadas[-3:]),
               holgura=base._bl_delta)
    for a in _acciones(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (2, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (un, st, base._state)
        assert (sim.fin[0] == CHOQUE) == bool(info["collided"])
        if term or trunc:
            break


@pytest.mark.parametrize("seed", range(8))
def test_simlote_con_dinamica_reservada(seed):
    """Con la dinamica reservada exacta (experimento 16, techo), SimLote sigue reproduciendo el entorno paso a
    paso. Sin sacudidas del rumbo, que son al azar."""
    from headland_rl.envs.reservada import MAX_RESERVED, ReservedDynamics, sample_reserved
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(200 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    rs = sample_reserved(rng, 2.0, p_active=0.8)
    rs.yaw_noise_dps = 0.0
    if seed == 0:  # todas a la vez, con el tope recortado a derechas
        rs = ReservedDynamics(steer_offset_deg=-2.0, steer_rate_deg_s=25.0, steer_asym=-0.2, speed_gain=0.15,
                              drift_mps=MAX_RESERVED.drift_mps, drift_dir_deg=200.0)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un, "reservada": rs})
    assert base._res_on or not rs.active()
    enviadas = []
    for a in _acciones(rng, 9):
        env.step(a)
        enviadas.append(a)
    sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                  (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(2, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(2, float(v)) for k, v in un.as_dict().items()}, ordenes=np.array(enviadas[-3:]),
               holgura=base._bl_delta, rv=base.reservada.as_dict())
    for a in _acciones(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (2, 1)))
        st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
        assert np.allclose(st, base._state, atol=1e-9), (rs, st, base._state)
        assert (sim.fin[0] == CHOQUE) == bool(info["collided"])
        if term or trunc:
            break


def test_actores_como_ppo_predict():
    from stable_baselines3 import PPO

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1))
    ms = [PPO("MlpPolicy", env, policy_kwargs={"net_arch": [64, 64], "log_std_init": -1.0}, use_sde=True,
              seed=s, device="cpu") for s in range(3)]
    act = Actores(ms)
    rng = np.random.default_rng(0)
    obs = rng.uniform(-1, 1, (5, 19)).astype(np.float32) * 3
    for j, m in enumerate(ms):
        ref = m.predict(obs, deterministic=True)[0]
        got = act(obs.astype(np.float64), np.full(5, j))
        assert np.allclose(got, ref, atol=1e-5)


@pytest.mark.parametrize("seed", range(4))
def test_simlote_vehiculo_por_fila(seed):
    """Con un vehiculo por fila, la fila del vehiculo real reproduce el entorno aunque el de `params` sea otro."""
    from headland_rl.envs.params import EpisodeParams
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled

    rng = np.random.default_rng(200 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    enviadas = []
    for a in _acciones(rng, 9):
        env.step(a)
        enviadas.append(a)
    v = base.params.vehicle
    veh = {"L": np.array([1.2, v.L, 2.3]), "delta_max": np.array([0.3, v.delta_max, 0.6]),
           "tau_v": np.array([0.8, v.tau_v, 0.1]), "tau_delta": np.array([0.2, v.tau_delta, 1.1])}
    sim = SimLote(EpisodeParams(crop=base.params.crop), base.dt, base.max_steps, base._cur_pos, base._cur_ang,
                  base.min_gear_time, (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
    sim.cargar(3, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches,
               un={k: np.full(3, float(x)) for k, x in un.as_dict().items()}, ordenes=np.array(enviadas[-3:]),
               holgura=base._bl_delta, veh=veh)
    base._min_row_dist = math.inf
    distinto = False
    for a in _acciones(rng, 400):
        _, _, term, trunc, info = env.step(a)
        sim.paso(np.tile(a, (3, 1)))
        st = np.array([sim.x[1], sim.y[1], sim.th[1], sim.v[1], sim.d[1]])
        assert np.allclose(st, base._state, atol=1e-9), (st, base._state)
        assert (sim.fin[1] == CHOQUE) == bool(info["collided"])
        if np.isfinite(info["min_row_dist"]):
            assert math.isclose(sim.fila[1], info["min_row_dist"], abs_tol=1e-9)
        distinto |= not np.isclose(sim.x[0], sim.x[1])
        if term or trunc:
            break
    assert distinto


@pytest.mark.parametrize("seed", range(4))
def test_filtro_verosimilitud_exacta(seed):
    """El filtro predice exactamente el entorno con el vehiculo real (batalla efectiva, con el subviraje)."""
    from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled
    from identificador import NV, UNM, VEH, FiltroVehiculo

    rng = np.random.default_rng(300 + seed)
    un = sample_unmodeled(rng, 1.0, p_active=0.8) if seed % 2 else UnmodeledDynamics()
    if seed == 1:  # todas a la vez
        un = UnmodeledDynamics(slope_bias_mps=0.2, slip_long=0.3, understeer=0.3, backlash_deg=3.0,
                               lag_speed_gain=1.0, deadband_mps=0.1, delay_steps=3)
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=seed, options={"unmodeled": un})
    pf = FiltroVehiculo(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=64)
    v = base.params.vehicle
    real = np.array([v.L / (1.0 - un.understeer), v.delta_max_deg, v.tau_v, v.tau_delta])
    pf.U[0, :NV] = (real - pf.lo) / pf.w
    pf.U[0, NV:] = np.array([getattr(un, k) for k in UNM]) / pf.umax
    pf.ret[0] = un.delay_steps
    assert len(VEH) == NV
    pasos = 0
    for a in _acciones(rng, 300):
        s0, g0 = base._state.copy(), base._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observar(s0, g0, a, base._state.copy())
        pasos += 1
        if term or trunc:
            break
    assert pf.LL[0] > -1e-9 and np.max(pf.LL[1:]) < pf.LL[0]
    LL, bl = pf._loglik(pf.U, pf.ret, np.zeros(pf.n), 0)  # toda la historia de una vez = paso a paso
    assert np.allclose(LL, pf.LL, rtol=1e-9, atol=1e-6)
    if un.backlash_deg > 0:
        assert math.isclose(bl[0], base._bl_delta, abs_tol=1e-12)


def test_residuo_muestras():
    """Las muestras de la correccion aprendida (experimento 16): sin datos salen de la distribucion a priori y la
    fila 0 es la de siempre (ceros); con datos de un vehiculo que avanza de mas, se concentran en torno a el."""
    from headland_rl.envs.reservada import ReservedDynamics
    from identificador import NV, PRIOR_POS, PRIOR_RUMBO, FiltroVehiculo

    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=4, options={"reservada": ReservedDynamics(speed_gain=0.2)})
    pf = FiltroVehiculo(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=64)
    R = pf.residuo_muestras(4001)
    assert R.shape == (4001, 7) and not R[0].any()
    assert np.allclose(R[1:].std(0), np.concatenate([PRIOR_POS, PRIOR_RUMBO]), rtol=0.1)
    assert np.abs(R[1:].mean(0)).max() < 0.01
    v = base.params.vehicle  # el vehiculo real en la particula 0, sin dinamica no modelada: solo queda el avance
    pf.U[0, :NV] = (np.array([v.L, v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
    pf.U[0, NV:], pf.ret[0] = 0.0, 0
    rng = np.random.default_rng(4)
    for a in _acciones(rng, 150):
        s0, g0 = base._state.copy(), base._gear
        _, _, term, trunc, _ = env.step(a)
        pf.observar(s0, g0, a, base._state.copy())
        if term or trunc:
            break
    assert len(pf.acc) >= 60
    R = pf.residuo_muestras(4001)
    assert np.array_equal(R[0], pf.residuo())
    assert abs(R[0, 0] - 0.2) < 0.03  # avanza un 20 % mas de lo que marcan las ruedas
    # el avance se confunde en parte con la deriva (misma direccion mientras no cambie el rumbo): la duda sobre el
    # coeficiente baja a menos de la mitad, y la del avance total por metro recorrido, mucho mas
    assert abs(R[1:, 0].mean() - R[0, 0]) < 0.01 and R[1:, 0].std() < 0.5 * PRIOR_POS[0]
    th = base._state[2]
    total = R[1:, 0] + R[1:, 2] * np.cos(th) + R[1:, 3] * np.sin(th)  # avance de mas por metro, yendo hacia delante
    assert total.std() < 0.2 * PRIOR_POS[0]


def test_simlote_correccion_por_copia():
    """Con una correccion aprendida distinta en cada copia, cada copia se mueve como si fuera la unica."""
    env = NormalizedActions(HeadlandTurnEnv(dr_mode="joint", privileged=True, dt=0.1, max_steps=500))
    base = env.unwrapped
    env.reset(seed=2)
    rng = np.random.default_rng(2)
    W = rng.normal(0, 0.05, (3, 7))
    acc = _acciones(rng, 60)

    def correr(res, k):
        sim = SimLote(base.params, base.dt, base.max_steps, base._cur_pos, base._cur_ang, base.min_gear_time,
                      (base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max))
        sim.res = res
        sim.cargar(k, base._state, base._gear, base._gear_timer, base._time_in_gear, base._steps, base._n_switches)
        for a in acc:
            sim.paso(np.tile(a, (k, 1)))
        return np.stack([sim.x, sim.y, sim.th, sim.v, sim.d], 1)

    juntas = correr(W, 3)
    for i in range(3):
        assert np.allclose(juntas[i], correr(W[i], 1)[0], atol=1e-12)
    assert not np.allclose(juntas[0], juntas[1])


ALUMNO = ROOT / "runs/F_pert/seed_0/student_best.pt"


@pytest.mark.skipif(not ALUMNO.exists(), reason="sin el alumno F_pert entrenado")
@pytest.mark.parametrize("m", [1, 7, 14])
def test_recuperacion_imaginada_igual_que_ejecutada(m, monkeypatch):
    """Con el vehiculo real y sin dinamica no modelada, lo que se imagina para una maniobra de recuperacion seguida
    de una politica es lo que ocurre al ejecutarla (sin replanificar)."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)  # rutas relativas, como en los scripts (la especificacion se separa por ':')
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:oraculo=1:recup=1")
    b = env.unwrapped
    v, d, T = rollout.MANIOBRAS[m]
    obs, _ = env.reset(seed=11)
    pol._reset()
    H = b.max_steps
    _, _, sim = pol._simular(pol._mu(obs), [("rec", (m, 0))], np.array([0]), np.zeros((1, H, 2)), None, H,
                             np.array([[v, d]]), np.array([T]), devolver_sim=True)
    reset = pol._reset

    def reset_y_fijar():  # la maniobra m y despues la politica propia, sin replanificar
        reset()
        pol.choice, pol.rec_sel, pol.t_rec = ("recc", 0), (v, d, T, 0), 0

    pol._reset, pol._planificar = reset_y_fijar, (lambda obs: None)
    obs, _ = env.reset(seed=11)
    fin = None
    for _ in range(H):
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            fin = 1 if info["success"] else (2 if info["collided"] else 3)
            break
    assert pol.pasos_recup == min(T, b._steps)
    assert sim.fin[0] == fin and sim.n[0] == b._steps
    st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
    assert np.allclose(st, b._state, atol=1e-3), (st, b._state)


def test_quorum():
    """quorum=q (experimento 17): los exitos de un plan que acaba bien con menos de q vehiculos imaginados pasan a
    valer 0,5; los demas planes no cambian. Con quorum_parado=1, solo si el vehiculo esta parado."""
    import types

    sys.path.insert(0, str(ROOT / "experiments/10_rollout"))
    import rollout

    S = np.array([[2.2, 2.1, 2.3, 2.2, 0.3],   # acaba bien con 4 de 5
                  [2.2, 2.1, 0.4, 0.9, 0.3],   # con 2 de 5
                  [0.7, 0.7, 0.7, 0.7, 0.7],   # parar: con ninguno
                  [2.2, 2.2, 2.2, 2.2, 2.2]])  # con todos
    ex = S >= 2.0

    def pol(q, parado, v):
        base = types.SimpleNamespace(estado_medido=lambda: np.array([0.0, 0.0, 0.0, v, 0.0]))
        return types.SimpleNamespace(quorum=q, quorum_parado=parado, base=base, posible=None)

    f = rollout.RolloutPolicy._con_quorum
    assert np.array_equal(f(pol(0, False, 0.0), S, ex), S)
    R = f(pol(4, False, 0.5), S, ex)
    assert np.array_equal(R[[0, 2, 3]], S[[0, 2, 3]]) and np.allclose(R[1], [0.5, 0.5, 0.4, 0.9, 0.3])
    R = f(pol(5, False, 0.5), S, ex)
    assert np.allclose(R[0], [0.5, 0.5, 0.5, 0.5, 0.3]) and np.array_equal(R[3], S[3])
    assert R[2].mean() > R[0].mean() and R[2].mean() > R[1].mean()  # sin quorum, parar queda por delante
    assert np.array_equal(f(pol(5, True, 0.5), S, ex), S)  # en marcha no se exige
    assert np.allclose(f(pol(5, True, 0.0), S, ex)[0], [0.5, 0.5, 0.5, 0.5, 0.3])


@pytest.mark.skipif(not ALUMNO.exists(), reason="sin el alumno F_pert entrenado")
def test_techo_imagina_lo_que_ocurre(monkeypatch):
    """Con techo=1 (experimento 16) el planificador imagina con el vehiculo real y toda su dinamica, tambien la
    reservada: lo que preve para la politica propia es lo que ocurre al ejecutarla sin replanificar."""
    import rollout
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.reservada import ReservedDynamics
    from headland_rl.envs.unmodeled import UnmodeledDynamics

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:modelo=filtro:"
                                   f"mu_pol=filtro:hipotesis=4:residuo=1:techo=1")
    b = env.unwrapped
    opts = {"unmodeled": UnmodeledDynamics(slip_long=0.1, backlash_deg=1.0, delay_steps=2),
            "reservada": ReservedDynamics(steer_offset_deg=1.5, steer_rate_deg_s=30.0, steer_asym=0.1, speed_gain=0.1,
                                          drift_mps=0.04, drift_dir_deg=70.0)}
    obs, _ = env.reset(seed=5, options=opts)
    for _ in range(5):  # unos pasos con la propia, para que haya ordenes en cola y holgura
        obs, *_ = env.step(pol(obs))
    pol._planificar(obs)
    assert len(pol.hip) == 1 and pol.res is None  # sin sacudidas del rumbo basta un vehiculo: el real
    H = b.max_steps - b._steps
    mu = pol._mu(obs)
    _, _, sim = pol._simular(mu, [("pol", 0)], np.array([0]), np.zeros((1, H, 2)), pol.hip, H, devolver_sim=True)
    pol.choice = ("pol", 0)
    pol._planificar = lambda obs: None  # la propia hasta el final, sin replanificar
    pol._mu = lambda obs: mu  # y con el mismo vehiculo para la politica que al imaginar
    fin, n0 = None, b._steps
    while fin is None:
        obs, _, term, trunc, info = env.step(pol(obs))
        if term or trunc:
            fin = 1 if info["success"] else (2 if info["collided"] else 3)
    assert sim.fin[0] == fin and sim.n[0] == b._steps - n0
    st = np.array([sim.x[0], sim.y[0], sim.th[0], sim.v[0], sim.d[0]])
    assert np.allclose(st, b._state, atol=1e-3), (st, b._state)


@pytest.mark.skipif(not ALUMNO.exists(), reason="sin el alumno F_pert entrenado")
def test_experto_en_la_sombra_anota_la_accion_ejecutada(monkeypatch):
    """Al destilar (experimento 12) conduce otro y el planificador solo opina: `ejecutada` debe dejar en su
    registro la accion que recibio el vehiculo, que es la que usan el retardo imaginado y el filtro."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.0)
    pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:modelo=filtro")
    b = env.unwrapped
    obs, _ = env.reset(seed=3)
    otra = np.array([0.5, -0.25])
    for k in range(7):
        a_exp = pol(obs)
        assert np.allclose(pol.enviadas[-1], np.clip(a_exp, -1, 1)) and len(pol.enviadas) == min(k + 1, 3)
        pol.ejecutada(otra)  # conduce otro
        assert np.allclose(pol.enviadas[-1], otra) and len(pol.enviadas) == min(k + 1, 3)
        assert np.allclose(pol.previo[2], otra) and np.array_equal(pol.previo[0], b.estado_medido())
        obs, *_ = env.step(otra.astype(np.float32))
    # el filtro ha visto las transiciones con la accion ejecutada
    assert len(pol.pf.acc) == 6 and all(np.allclose(a, otra) for a in pol.pf.acc)
