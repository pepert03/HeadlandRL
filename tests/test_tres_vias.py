"""Pruebas de los experimentos 18 (base solo de actuadores, familia con topes) y 19 (modelo de lo posible)."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for d in ("experiments/10_rollout", "experiments/16_modelo_hibrido", "experiments/19_posible"):
    sys.path.insert(0, str(ROOT / d))

ALUMNO = ROOT / "runs/F_pert/seed_0/student_best.pt"


def _pesos_posible(sesgo: float) -> dict:
    """Una red que no mira nada: la probabilidad es sigmoide(sesgo)."""
    from posible import N_RASGOS

    return {"mu": np.zeros(N_RASGOS), "sd": np.ones(N_RASGOS), "W1": np.zeros((N_RASGOS, 4)), "b1": np.zeros(4),
            "W2": np.zeros((4, 4)), "b2": np.zeros(4), "W3": np.zeros((4, 1)), "b3": np.array([sesgo])}


def test_posible_aprende_una_regla_y_promedia_con_el_filtro():
    """El modelo de lo posible aprende una regla sencilla (cabe si la cabecera mide mas de 1,3 radios de giro) y,
    con un filtro, da la media ponderada de la probabilidad de cada particula."""
    pytest.importorskip("torch")
    from posible import Posible, entrenar, rasgos

    rng = np.random.default_rng(0)
    n = 3000
    hw, rs, nl = rng.uniform(4, 9, n), rng.uniform(2, 3, n), rng.integers(1, 4, n)
    L, dm = rng.uniform(1.4, 2.2, n), np.radians(rng.uniform(22, 38, n))
    y = (hw / (L / np.tan(dm)) > 1.3).astype(float)
    m = Posible(entrenar(rasgos(hw, rs, nl, L, dm), y, epocas=40))
    p = m.prob(hw, rs, nl, L, dm)
    assert ((p > 0.5) == (y > 0.5)).mean() > 0.95
    assert m.prob(9.0, 2.5, 1, 1.5, np.radians(38)) > 0.9 > 0.1 > m.prob(4.0, 2.5, 1, 2.2, np.radians(22))

    # filtro de dos particulas: una agil con peso 0,25 y una torpe con peso 0,75
    lo, w = np.array([1.4, 22.0, 0.1, 0.1]), np.array([0.8, 16.0, 1.0, 1.0])
    pf = types.SimpleNamespace(lo=lo, w=w, U=np.array([[0.1, 1.0, 0.5, 0.5], [1.0, 0.0, 0.5, 0.5]]),
                               pesos=lambda: np.array([0.25, 0.75]))
    crop = types.SimpleNamespace(headland_width=6.0, row_spacing=2.5, n_lanes=1, end_angle_deg=0.0)
    p1 = m.prob(6.0, 2.5, 1, 1.48, np.radians(38.0))
    p2 = m.prob(6.0, 2.5, 1, 2.2, np.radians(22.0))
    assert np.isclose(m.prob_filtro(crop, pf), 0.25 * p1 + 0.75 * p2)


def test_quorum_solo_donde_parece_imposible():
    """Con el modelo de lo posible (experimento 19), el quorum pos_q solo se exige si la probabilidad queda por
    debajo de pos_uq; por encima, las notas no cambian."""
    import rollout

    S = np.array([[2.2, 2.1, 2.3, 0.4, 0.3],   # acaba bien con 3 de 5
                  [0.7, 0.7, 0.7, 0.7, 0.7]])  # parar
    ex = S >= 2.0

    def pol(p):
        base = types.SimpleNamespace(estado_medido=lambda: np.array([0.0, 0.0, 0.0, 0.5, 0.0]))
        return types.SimpleNamespace(quorum=0, quorum_parado=False, base=base, posible=object(), p_pos=p,
                                     pos_uq=0.5, pos_q=4)

    f = rollout.RolloutPolicy._con_quorum
    assert np.array_equal(f(pol(0.8), S, ex), S)
    R = f(pol(0.2), S, ex)
    assert np.allclose(R[0], [0.5, 0.5, 0.5, 0.4, 0.3]) and np.array_equal(R[1], S[1])
    assert R[1].mean() > R[0].mean()  # con la maniobra en duda, parar queda por delante


@pytest.mark.skipif(not ALUMNO.exists(), reason="sin el alumno F_pert entrenado")
@pytest.mark.parametrize("sesgo, veto", [(-9.0, True), (9.0, False)])
def test_planificador_con_modelo_de_lo_posible(monkeypatch, sesgo, veto):
    """pos_uv: si el modelo dice que la maniobra es imposible, el planificador no arranca; si dice que es posible,
    conduce como siempre. En los dos casos anota la probabilidad en episodes.csv."""
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    rel = Path(f"runs/posible19/_prueba_{int(veto)}.npz")
    (ROOT / rel).parent.mkdir(parents=True, exist_ok=True)
    np.savez(ROOT / rel, **_pesos_posible(sesgo))
    try:
        env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5)
        pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:maestros=propio:modelo=filtro:"
                                       f"mu_pol=filtro:hipotesis=4:posible={rel.as_posix()}:pos_uq=0.5:pos_uv=0.3")
        obs, _ = env.reset(seed=7)
        x0 = env.unwrapped._state[:2].copy()
        for _ in range(30):
            obs, _, term, trunc, _ = env.step(pol(obs))
            if term or trunc:
                break
        movido = float(np.hypot(*(env.unwrapped._state[:2] - x0)))
        if veto:
            assert movido < 0.02 and pol.choice == ("parar", 0) and pol.extra["frac_veto"] == 1.0
            assert pol.extra["p_posible"] < 0.01
        else:
            assert movido > 0.3 and pol.extra["frac_veto"] == 0.0 and pol.extra["frac_prudente"] == 0.0
            assert pol.extra["p_posible"] > 0.99
    finally:
        (ROOT / rel).unlink()


def test_base_solo_actuadores_deja_el_movimiento_como_hoy(tmp_path):
    """Base.cargar(cin=False) (experimento 18): la posicion y el rumbo se corrigen exactamente como hoy (funciones
    a mano); la respuesta de la velocidad y del volante, con la red."""
    from base import Base

    rng, k = np.random.default_rng(1), 3
    pesos = {"K1": rng.normal(0, 0.5, (4, 8)), "k1": np.zeros(8), "K2": rng.normal(0, 0.5, (8, k)), "k2": np.zeros(k),
             "A1": rng.normal(0, 0.5, (7, 8)), "a1": np.zeros(8), "A2": rng.normal(0, 0.5, (8, k)), "a2": np.zeros(k),
             "prior_pos": np.full(2 * k, 400.0), "prior_rumbo": np.full(k, 3000.0),
             "prior_v": np.full(7 + k, 1e4), "prior_d": np.full(7 + k, 1e4), "sigma_pos": 0.02, "sigma_rumbo": 0.01,
             "sigma_d": 0.03}
    f = tmp_path / "base.npz"
    np.savez(f, **pesos)
    b, mano, entera = Base.cargar(f, 0.1, 0.83, cin=False), Base.solo_mano(0.1, 0.83), Base.cargar(f, 0.1, 0.83)
    T = 60
    za, zk, Y = rng.normal(0, 0.5, (T, 7)), rng.normal(0, 0.5, (T, 4)), rng.normal(0, 0.01, (T, 5))
    pb, pm, pe = b.posterior(za, zk, Y), mano.posterior(za, zk, Y), entera.posterior(za, zk, Y)
    for r in ("pos", "rumbo"):
        assert np.allclose(pb[r][0], pm[r][0]) and np.allclose(pb[r][1], pm[r][1])
    for r in ("v", "d"):
        assert np.allclose(pb[r][0], pe[r][0]) and len(pb[r][0]) == 7 + k and len(pm[r][0]) == 0
    assert b.kk == 0 and b.ka == k and b.sigma["d"] == 0.03 and b.sigma["pos"] == mano.sigma["pos"]


def test_familia_con_topes():
    """FamiliaTopes (experimento 18): el volante no gira mas rapido que su limite ni pasa de su tope de cada lado,
    la velocidad no pasa de la suya, y sin ningun tope activo es exactamente la familia de siempre."""
    from familia import Familia, FamiliaTopes

    k = 200
    sim = types.SimpleNamespace(v=np.zeros(k), d=np.zeros(k), d_lim=np.full(k, 0.5), v_rev=0.5, v_max=0.83,
                                a_v=np.full(k, 0.3), dt=0.1, gear=np.ones(k))
    fam = FamiliaTopes(k, np.random.default_rng(3), 0.83, registrar=False)
    assert np.isfinite(fam.rate).sum() > 20 and (fam.lim_i > 0).sum() > 20 and (fam.top_f > 0).sum() > 20
    assert fam.lim_i.max() <= 0.3 and np.degrees(fam.rate[np.isfinite(fam.rate)]).min() >= 12.0
    v_t, d_cmd, a_d = np.full(k, 0.83), np.full(k, 0.5), np.full(k, 0.9)
    for _ in range(80):
        v_a, d_a = fam.actuadores(sim, sim.v, sim.d, v_t, d_cmd, a_d)
        assert (np.abs(d_a - sim.d) <= fam.rate * sim.dt + 1e-12).all()
        sim.v, sim.d = v_a, d_a
    assert (sim.d <= 0.5 * (1.0 - fam.lim_i) + 1e-12).all() and (sim.v <= 0.83 * (1.0 - fam.top_f) + 1e-12).all()
    from simulador import D_ABS

    orden = 0.5 * (1.0 + fam.g_d) * (1.0 + fam.c_d * 0.5 / D_ABS)  # lo que pide de verdad cada copia
    con_tope = (fam.lim_i > 0.05) & (orden > 0.5 * (1.0 - fam.lim_i) + 0.02) & (fam.q_d == 0)
    assert con_tope.sum() > 5
    assert np.allclose(sim.d[con_tope], 0.5 * (1.0 - fam.lim_i[con_tope]), atol=1e-3)

    # mismas copias sin topes: la familia de siempre, numero a numero
    a, b = Familia(k, np.random.default_rng(3), 0.83, registrar=False), FamiliaTopes(k, np.random.default_rng(3), 0.83,
                                                                                    registrar=False)
    b.lim_i[:], b.lim_d[:], b.rate[:], b.top_f[:], b.top_r[:] = 0.0, 0.0, np.inf, 0.0, 0.0
    sim.v, sim.d = np.full(k, 0.2), np.full(k, 0.1)
    ra, rb = a.actuadores(sim, sim.v, sim.d, v_t, -d_cmd, a_d), b.actuadores(sim, sim.v, sim.d, v_t, -d_cmd, a_d)
    assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
