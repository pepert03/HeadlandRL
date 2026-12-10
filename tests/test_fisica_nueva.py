"""Experimento 34: terrenos no vistos, dinamica reservada de los actuadores en MuJoCo y reajuste con registros.

Las pruebas con torch (`test_reajuste_*`) solo se pasan en el CESGA: el portatil se queda sin memoria.
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments/21_latente"))
sys.path.insert(0, str(RAIZ / "experiments/34_latente_fisica_nueva"))

from headland_rl.envs.fisica_mujoco import Terreno, sample_terreno  # noqa: E402
from headland_rl.envs.params import VehicleParams  # noqa: E402
from headland_rl.envs.reservada import ReservedDynamics  # noqa: E402


def _campo_de_siempre(rng, nivel):
    """La cuenta de `sample_terreno` antes del experimento 34, copiada tal cual."""
    n = max(float(nivel), 0.0)
    if n == 0.0:
        return Terreno()
    f = min(n, 2.0) - 1.0
    if f <= 0:
        mu, pen = rng.uniform(1.0 - 0.5 * n, 1.0 - 0.1 * n), rng.uniform(0.0, 6.0 * n)
    else:
        mu, pen = rng.uniform(0.5 - 0.2 * f, 0.9 - 0.3 * f), rng.uniform(4.0 * f, 6.0 + 4.0 * f)
    return Terreno(mu=float(mu), pendiente_deg=float(pen), dir_deg=float(rng.uniform(0.0, 360.0)),
                   rodadura=float(rng.uniform(0.0, 8.0 * min(n, 2.0))))


def test_el_campo_de_siempre_no_cambia():
    for nivel in (0.0, 0.4, 1.0, 1.5, 2.0, 3.0):
        for s in range(20):
            a = sample_terreno(np.random.default_rng(s), nivel)
            assert a == _campo_de_siempre(np.random.default_rng(s), nivel)
            assert a == sample_terreno(np.random.default_rng(s), nivel, "campo")


def test_barro_y_ladera_quedan_fuera_de_lo_entrenado_y_se_pueden_conducir():
    rng = np.random.default_rng(0)
    visto = [sample_terreno(rng, rng.uniform(0.0, 2.0)) for _ in range(4000)]  # lo que sortea el entrenamiento
    mu_min, pen_max = min(t.mu for t in visto), max(t.pendiente_deg for t in visto)
    assert mu_min >= 0.3 and pen_max <= 10.0
    for fam in ("barro", "ladera"):
        ts = [sample_terreno(rng, 1.0, fam) for _ in range(2000)]
        if fam == "barro":
            assert all(0.18 <= t.mu <= 0.28 < mu_min and t.pendiente_deg <= 2.0 for t in ts)
        else:
            assert all(pen_max < 11.0 <= t.pendiente_deg <= 15.0 and t.mu >= 0.75 for t in ts)
        # traccion trasera con la mitad del peso atras: sube si 0,5 * agarre supera a la pendiente y a la rodadura
        # (4 ruedas, radio 0,28 m, unos 560 kg)
        for t in ts:
            freno = math.sin(math.radians(t.pendiente_deg)) + 4 * t.rodadura / 0.28 / (560 * 9.81)
            assert 0.5 * t.mu * math.cos(math.radians(t.pendiente_deg)) > freno, (fam, t)
    with pytest.raises(AssertionError):
        sample_terreno(rng, 1.0, "hielo")


def _fisica(reservada=None, tau_delta=0.5):
    from headland_rl.envs.fisica_mujoco import FisicaMuJoCo

    v = VehicleParams(L=1.69, delta_max_deg=26.0, tau_v=0.3, tau_delta=tau_delta, v_max=0.83)
    f = FisicaMuJoCo(v, Terreno(), 0.1, "", reservada)
    f.reset(np.zeros(5))
    return f, v


def _conducir(f, v, vel, delta, pasos):
    est = [f.estado()]
    for _ in range(pasos):
        est.append(f.mover(vel, delta, v.tau_v, v.tau_delta))
    return np.array(est)


def test_reservada_en_mujoco_sin_efectos_no_cambia_nada():
    pytest.importorskip("mujoco")
    a = _conducir(*_fisica(None), 0.8, 0.2, 30)
    b = _conducir(*_fisica(ReservedDynamics()), 0.8, 0.2, 30)
    c = _conducir(*_fisica(ReservedDynamics(drift_mps=0.05, yaw_noise_dps=2.0)), 0.8, 0.2, 30)  # no se aplican aqui
    assert np.array_equal(a, b) and np.array_equal(a, c)


def test_reservada_en_mujoco_avance_ruedas_descentradas_y_direccion_lenta():
    pytest.importorskip("mujoco")
    # avanza un 15 % mas de lo que marcan las ruedas
    e0 = _conducir(*_fisica(None), 0.8, 0.0, 60)
    e1 = _conducir(*_fisica(ReservedDynamics(speed_gain=0.15)), 0.8, 0.0, 60)
    marcado = lambda e: float(np.sum(e[1:, 3]) * 0.1)  # noqa: E731
    assert abs(e0[-1, 0] / marcado(e0) - 1.0) < 0.03
    assert abs(e1[-1, 0] / marcado(e1) - 1.15) < 0.03
    assert abs(e1[-1, 3] - e0[-1, 3]) < 0.02  # lo que marcan las ruedas es lo mismo
    # ruedas descentradas 2 grados: el volante marca casi recto y el vehiculo gira (el servo de la direccion
    # cede algo ante el empuje del suelo: las ruedas quedan a 1,4 grados y no a 2)
    e2 = _conducir(*_fisica(ReservedDynamics(steer_offset_deg=2.0)), 0.8, 0.0, 50)
    assert abs(e2[-1, 4]) < math.radians(1.0) and abs(e0[-1, 2]) < 0.01
    esperado = 0.8 / 1.69 * math.tan(math.radians(2.0)) * 5.0
    assert 0.4 * esperado < e2[-1, 2] < 1.2 * esperado
    # el actuador de direccion no gira a mas de 25 grados por segundo
    libre = _conducir(*_fisica(None, tau_delta=0.1), 0.0, math.radians(20.0), 2)
    lento = _conducir(*_fisica(ReservedDynamics(steer_rate_deg_s=25.0), tau_delta=0.1), 0.0, math.radians(20.0), 2)
    assert libre[-1, 4] > math.radians(12.0) and lento[-1, 4] < math.radians(5.0 + 1.0)


def test_el_entorno_aplica_el_tope_de_giro_recortado_y_la_familia():
    pytest.importorskip("mujoco")
    from headland_rl.envs.headland_env import HeadlandTurnEnv

    res = ReservedDynamics(steer_asym=0.5)  # el giro a izquierdas, a la mitad
    env = HeadlandTurnEnv(fisica="mujoco", terreno_level=1.0, terreno_familia="barro", reservada=res)
    env.reset(seed=3)
    assert 0.18 <= env.terreno.mu <= 0.28
    d_lim = env.params.vehicle.delta_max
    for _ in range(40):
        env._mover(0.3, d_lim)
    izq = float(env._state[4])
    env.reset(seed=3)
    for _ in range(40):
        env._mover(0.3, -d_lim)
    der = float(env._state[4])
    assert abs(izq - 0.5 * d_lim) < math.radians(1.5) and abs(der + d_lim) < math.radians(1.5)


def test_episodios_recortar_y_partir(tmp_path):
    import reajustar as ra

    rng = np.random.default_rng(0)
    for k, largos in enumerate([(10, 20, 30), (5, 5)]):
        n = sum(largos)
        corte = np.zeros(n, np.float32)
        corte[np.cumsum(largos) - 1] = 1.0
        np.savez(tmp_path / f"reg_{k:02d}.npz", o=rng.normal(size=(n, 19)).astype(np.float32),
                 o2=np.zeros((n, 19), np.float32), a=np.zeros((n, 2), np.float32), r=np.full(n, k, np.float32),
                 fin=corte, corte=corte, m=np.zeros((n, 30), np.float32),
                 paso=np.concatenate([np.arange(x) for x in largos]).astype(np.float32))
    eps = ra.episodios(tmp_path)
    # el primero de cada proceso, luego el segundo de cada uno...
    assert [(len(e["r"]), int(e["r"][0])) for e in eps] == [(10, 0), (5, 1), (20, 0), (5, 1), (30, 0)]
    assert all(e["corte"][-1] == 1 and e["corte"][:-1].sum() == 0 and e["paso"][0] == 0 for e in eps)
    # 15 decisiones son 7,5 s: con 0,2 minutos (12 s = 24 decisiones) entran los tres primeros episodios
    assert [len(e["r"]) for e in ra.recortar(eps, 0.2)] == [10, 5, 20]
    ent, apa = ra.partir(eps)
    assert len(ent) == 4 and len(apa) == 1 and apa[0] is eps[-1]


def test_reajuste_solo_el_mundo_no_toca_lo_demas():
    torch = pytest.importorskip("torch")
    import reajustar as ra
    from tdmpc import TRAZA, Agente, Cfg

    torch.manual_seed(0)
    ag = Agente(Cfg(repetir=5, gamma=0.995 ** 5, residual=True, w_fin=5.0, mem=8))
    ag.preparar()
    c = ag.cfg
    H, B = c.horizon, 32
    lote = (torch.rand(H, B, c.obs_dim), torch.rand(H, B, 2) * 2 - 1, torch.randn(H, B), torch.rand(H, B, c.obs_dim),
            (torch.rand(H, B) < 0.1).float(), torch.ones(H, B), torch.randn(B, c.mem + H, TRAZA))
    antes = {k: v.clone() for k, v in ag.state_dict().items()}
    m0 = ag.actualizar(*lote, medir=True)
    assert all(torch.equal(v, antes[k]) for k, v in ag.state_dict().items()), "medir no aprende nada"
    for nombre in ra.CONGELADAS_M:
        if hasattr(ag, nombre):
            for p in getattr(ag, nombre).parameters():
                p.requires_grad_(False)
    for _ in range(20):
        ag.actualizar(*lote, mundo=True)
    desp = ag.state_dict()
    cambia = {k.split(".")[0] for k in antes if not torch.equal(antes[k], desp[k])}
    assert cambia == {"dyn", "rew", "term"}, cambia
    assert ag.actualizar(*lote, medir=True)["mundo"] < m0["mundo"]
    # juntar dos lotes
    doble = ra.juntar(lote, lote)
    assert doble[0].shape == (H, 2 * B, c.obs_dim) and doble[6].shape == (2 * B, c.mem + H, TRAZA)


def test_reajuste_completo_si_toca_el_valor_y_la_politica():
    torch = pytest.importorskip("torch")
    from tdmpc import TRAZA, Agente, Cfg

    torch.manual_seed(0)
    ag = Agente(Cfg(repetir=5, gamma=0.995 ** 5, residual=True, w_fin=5.0, mem=8))
    ag.preparar()
    c = ag.cfg
    H, B = c.horizon, 32
    lote = (torch.rand(H, B, c.obs_dim), torch.rand(H, B, 2) * 2 - 1, torch.randn(H, B), torch.rand(H, B, c.obs_dim),
            (torch.rand(H, B) < 0.1).float(), torch.ones(H, B), torch.randn(B, c.mem + H, TRAZA))
    antes = {k: v.clone() for k, v in ag.state_dict().items()}
    r = ag.actualizar(*lote)
    cambia = {k.split(".")[0] for k in antes if not torch.equal(antes[k], ag.state_dict()[k])}
    assert {"enc", "mem_gru", "dyn", "rew", "term", "Q", "pi", "Q_lenta"} <= cambia
    assert {"total", "mundo", "cons", "rew", "val", "term", "pi", "q"} <= set(r)
