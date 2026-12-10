"""Opciones del planificador del 17 de noviembre (experimento 10, sexta ronda) y piezas de la curva de rotura."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/10_rollout"))

from headland_rl.envs.reservada import sample_reserved  # noqa: E402

ALUMNO = ROOT / "runs/F_pert/seed_0/student_best.pt"
con_modelos = pytest.mark.skipif(not ALUMNO.exists(), reason="sin el alumno F_pert entrenado")
BASE = "maestros=0,1:modelo=filtro:hipotesis=2:filtro=2:mu_pol=filtro:recup=1:maniobras=atras23:particulas=64"


def _episodio(monkeypatch, spec: str, seed: int = 4, pasos: int = 60):
    import rollout
    from headland_rl.config import build_env, load_config

    monkeypatch.chdir(ROOT)
    env = build_env(load_config("configs/train_F_pert.yaml"), unmodeled_level=0.5)
    pol = rollout.make_policy(env, f"{ALUMNO.relative_to(ROOT).as_posix()}:{spec}")
    obs, _ = env.reset(seed=seed)
    acc = []
    for _ in range(pasos):
        a = pol(obs)
        acc.append(np.array(a, dtype=float))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    return np.array(acc), pol


@con_modelos
def test_opciones_apagadas_o_inalcanzables_no_cambian_nada(monkeypatch):
    ref, _ = _episodio(monkeypatch, BASE)
    # un umbral de holgura imposible nunca se cumple: se planifica siempre, como sin la opcion
    a, pol = _episodio(monkeypatch, BASE + ":perezoso=10")
    assert np.array_equal(ref, a) and pol.extra["frac_perezoso"] == 0.0
    # un limite de tramos que no se alcanza y sin coste por cambio de marcha no altera ninguna nota
    b, _ = _episodio(monkeypatch, BASE + ":tramos=99")
    assert np.array_equal(ref, b)


@con_modelos
def test_perezoso_prudente_y_apertura_funcionan(monkeypatch):
    a, pol = _episodio(monkeypatch, BASE + ":perezoso=0.05")
    assert 0.0 <= pol.extra["frac_perezoso"] <= 1.0 and pol.n_planes == len(a) // 5 + (len(a) % 5 > 0)
    _, pol = _episodio(monkeypatch, BASE + ":prudente=1:tramos=5:w_cambio=0.03:inicio=1")
    assert pol.extra["apertura"] in (0, 1) and pol.prudente and pol.tramos == 5


@con_modelos
def test_subconjunto_y_extra_de_la_reserva(monkeypatch):
    import rollout

    monkeypatch.chdir(ROOT)
    al = ALUMNO.relative_to(ROOT).as_posix()
    todos = rollout.maestros(al, "todos+E")
    sub = rollout.maestros(al, "todos+E", sub="s3n7")
    assert len(todos) == 20 and len(sub) == 7 and sub[0] == todos[0] and set(sub) <= set(todos)
    assert sub == rollout.maestros(al, "todos+E", sub="s3n7") != rollout.maestros(al, "todos+E", sub="s4n7")
    assert rollout.maestros(al, "propio", extra="a.zip+b.zip")[1:] == ["a.zip", "b.zip"]


def test_dinamica_reservada_por_encima_del_nivel_1():
    rng = np.random.default_rng(0)
    v = [sample_reserved(rng, 2.0) for _ in range(200)]
    assert max(abs(r.steer_offset_deg) for r in v) > 2.0  # se extrapola por encima del maximo de nivel 1
    assert max(abs(r.steer_offset_deg) for r in v) <= 4.0
    assert min(r.steer_rate_deg_s for r in v if r.steer_rate_deg_s > 0) >= 15.0  # con un suelo razonable


def test_filtro_con_otra_velocidad_maxima():
    from identificador import FiltroVehiculo

    pf = FiltroVehiculo(0.1, 0.83, 0.5, n=32)
    assert (pf.v_lim, pf.vr_lim) == (0.83, 0.5)
    # vehiculo a la mitad de velocidad: con la orden al tope acelera hasta 0,415, no hasta 0,83
    pf.v_lim, pf.vr_lim = 0.415, 0.25
    s0 = np.array([0.0, 0.0, 1.57, 0.40, 0.0])
    s1 = np.array([0.0, 0.0405, 1.57, 0.41, 0.0])
    pf.observar(s0, 1, np.array([1.0, 0.0]), s1)
    lento = pf.LL.copy()
    pf2 = FiltroVehiculo(0.1, 0.83, 0.5, n=32)
    pf2.observar(s0, 1, np.array([1.0, 0.0]), s1)
    assert lento.max() > pf2.LL.max()  # la transicion se explica mejor sabiendo el tope real
