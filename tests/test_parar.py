"""Experimento 33: la regla de parar del conjunto de modelos del mundo (experiments/21_latente/regla.py) y su
eleccion con trazas (experiments/33_latente_parar/elegir.py). Las dos primeras partes no usan torch."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments/21_latente"))
sys.path.insert(0, str(RAIZ / "experiments/33_latente_parar"))

import elegir as el  # noqa: E402
from regla import ABANDONA, NO_ARRANCA, SIGUE, Regla, dispara  # noqa: E402


def _episodios(n=300, semilla=0):
    """Trazas de juguete: los imposibles tienen la nota mas baja y mas choques imaginados."""
    rng = np.random.default_rng(semilla)
    eps = []
    for i in range(n):
        posible = bool(rng.random() < 0.7)
        T = int(rng.integers(3, 40))
        nota = rng.normal(15.0 if posible else -8.0, 12.0, T).round(2)
        choque = rng.binomial(3, 0.05 if posible else 0.4, T)
        completa = posible and rng.random() < 0.9
        eps.append(dict(examen="dev_set_v2" if i % 2 else "dev_borde_v1", cond=("mj1", "mj2", "mj1s")[i % 3], id=i,
                        posible=posible, regimen="x", completa=bool(completa), choca=bool(not completa and rng.random() < 0.6),
                        nota=nota, choque=choque))
    return eps


def test_con_las_opciones_de_siempre_la_regla_no_cambia():
    """veto y aborta solos hacen lo que hacia latente.py en los experimentos 27 a 31."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        nota = rng.normal(0, 10, int(rng.integers(1, 30)))
        veto, aborta = float(rng.normal(0, 5)), float(rng.normal(-8, 5))
        antes = (-1, SIGUE)
        for i, v in enumerate(nota):  # el codigo anterior: u = veto if t0 else aborta; para si nota < u
            if v < (veto if i == 0 else aborta):
                antes = (i, NO_ARRANCA if i == 0 else ABANDONA)
                break
        assert dispara(Regla(veto=veto, aborta=aborta), nota, np.zeros(len(nota), int)) == antes
    assert not Regla().activa and Regla(choque=2).activa
    assert dispara(Regla(), [-100.0, -100.0], [3, 3]) == (-1, SIGUE)


def test_persistencia_y_choque_imaginado():
    nota = [5, -9, 5, -9, -9, -9, 5]
    assert dispara(Regla(aborta=-5), nota, [0] * 7) == (1, ABANDONA)
    assert dispara(Regla(aborta=-5, persiste=2), nota, [0] * 7) == (4, ABANDONA)
    assert dispara(Regla(aborta=-5, persiste=3), nota, [0] * 7) == (5, ABANDONA)
    assert dispara(Regla(aborta=-5, persiste=4), nota, [0] * 7) == (-1, SIGUE)
    # la racha cuenta desde la primera decision, pero abandonar solo puede a partir de la segunda
    assert dispara(Regla(aborta=-5, persiste=2), [-9, -9, 5], [0] * 3) == (1, ABANDONA)
    assert dispara(Regla(aborta=-5), [-9, 5, 5], [0] * 3) == (-1, SIGUE)
    ch = [0, 1, 2, 2, 3, 0, 0]
    assert dispara(Regla(choque=2), [5] * 7, ch) == (2, ABANDONA)
    assert dispara(Regla(choque=2, choque_k=3), [5] * 7, ch) == (4, ABANDONA)
    assert dispara(Regla(choque=3, choque_k=2), [5] * 7, ch) == (-1, SIGUE)
    assert dispara(Regla(choque=1), [5, 5], [1, 0]) == (0, NO_ARRANCA)  # en la primera decision es no arrancar


def test_la_cuenta_con_tablas_coincide_con_la_regla_del_examen():
    eps = _episodios()
    fv, combos_a, fa, fc = el.tablas(eps)
    rng = np.random.default_rng(2)
    for _ in range(60):
        iv, ia, ic = int(rng.integers(len(el.VETOS))), int(rng.integers(len(combos_a))), int(rng.integers(len(el.CHOQUES)))
        (u, k), (m, kc) = combos_a[ia], el.CHOQUES[ic]
        r = dict(veto=el.VETOS[iv], aborta=u, persiste=k, choque=m, choque_k=kc)
        uno = np.array([d[0] >= 0 for d in el.aplica(eps, r)])
        assert np.array_equal(uno, fv[iv] | fa[ia] | fc[ic]), r


def test_elegir_respeta_el_presupuesto_y_ordena_por_choques_en_imposibles():
    eps = _episodios(400, semilla=3)
    pres = {"sin": 4, "con": 2}
    todas = el.elegir(eps, pres)
    assert todas and all(r["perdidas_sin"] <= 4 and r["perdidas_con"] <= 2 for r in todas)
    assert all(a["choques_imp"] <= b["choques_imp"] for a, b in zip(todas, todas[1:]))
    mejor = todas[0]
    d = el.aplica(eps, mejor)
    dev = lambda e: e["examen"] == "dev_set_v2" and e["posible"] and e["completa"]
    assert sum(dev(e) and e["cond"] in el.SIN and x[0] >= 0 for e, x in zip(eps, d)) == mejor["perdidas_sin"]
    assert sum(e["choca"] and not e["posible"] and x[0] < 0 for e, x in zip(eps, d)) == mejor["choques_imp"]
    sin_nada = sum(e["choca"] and not e["posible"] for e in eps)
    assert mejor["choques_imp"] < sin_nada
    # con mas presupuesto no puede salir peor, y las opciones se escriben como las lee el examen
    assert el.elegir(eps, {"sin": 40, "con": 20})[0]["choques_imp"] <= mejor["choques_imp"]
    assert el.texto(dict(veto=-3.0, aborta=-20.0, persiste=2, choque=2, choque_k=1)) == "veto=-3:aborta=-20:persiste=2:choque=2"
    assert set(el.resumen(eps, mejor)) == {"dev_borde_v1/sin", "dev_borde_v1/con", "dev_set_v2/sin", "dev_set_v2/con"}


# ------------------------------------------------------------------ con torch (se pasan en el CESGA)
def test_final_imaginado_dice_cuando_y_como_acaba():
    torch = pytest.importorskip("torch")
    from tdmpc import Agente, Cfg

    torch.manual_seed(0)
    ag = Agente(Cfg(hidden=32, latent=32, repetir=5, residual=True, w_fin=5.0))
    z = ag.codificar(torch.randn(4, ag.cfg.obs_dim))
    a = torch.zeros(4, 2)
    with torch.no_grad():
        ag.term[-1].bias.fill_(-50.0)  # nunca predice final
        paso, r = ag.final_imaginado(z, a, 6)
        assert paso.tolist() == [-1] * 4 and r.abs().sum() == 0
        ag.term[-1].bias.fill_(50.0)  # siempre: se acaba en la primera decision, con la recompensa de esa decision
        paso, r = ag.final_imaginado(z, a, 6)
        assert paso.tolist() == [0] * 4
        assert torch.allclose(r, ag.recompensa(z, a))
    assert ag.final_imaginado(z, a, 0)[0].tolist() == [-1] * 4


def test_la_traza_no_cambia_la_conduccion_y_la_regla_nueva_para(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("mujoco")
    import os

    sys.path.insert(0, str(RAIZ / "src"))
    from headland_rl.config import build_env, load_config
    from latente import make_policy
    from tdmpc import Agente, Cfg

    monkeypatch.chdir(RAIZ)
    torch.manual_seed(0)
    for s in range(2):
        torch.save(Agente(Cfg(hidden=32, latent=32, repetir=5, residual=True, w_fin=5.0, mem=8)).pesos(), tmp_path / f"m{s}.pt")
    env = build_env(load_config("configs/train_lat_mj.yaml"))
    rel = os.path.relpath(tmp_path, RAIZ).replace("\\", "/")
    base = f"{rel}/m0.pt+{rel}/m1.pt:plan=0:im=4:elige=min"

    def conduce(spec, pasos=40):
        pol = make_policy(env, spec)
        obs, _ = env.reset(seed=3)
        acc = []
        for _ in range(pasos):
            a = pol(obs)
            acc.append(np.array(a, dtype=np.float64))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
        return pol, np.array(acc)

    p0, a0 = conduce(base)
    p1, a1 = conduce(base + ":traza=1")
    assert np.array_equal(a0, a1) and "tr_nota" not in p0.extra
    n = int(p1.extra["n_dec"])
    assert n == -(-len(a1) // 5) and n >= 2  # una decision cada 5 pasos del simulador
    assert len(p1.extra["tr_nota"].split(";")) == n == len(p1.extra["tr_choque"]) == len(p1.extra["tr_min"].split(";"))
    assert abs(float(p1.extra["tr_nota"].split(";")[0]) - p1.extra["v0"]) < 0.006
    assert set(p1.extra["tr_choque"]) <= set("012")
    # una regla que siempre dispara: a la tercera decision con persiste=2 (la racha cuenta desde la primera)
    p2, a2 = conduce(base + ":aborta=1e9:persiste=2:traza=1")
    assert p2.extra["abortado"] == 1 and int(p2.extra["n_dec"]) == 2 and np.array_equal(a2[:5], a0[:5])
    assert np.all(a2[5:, 0] == 0.0)
    # la misma regla, contada sobre la traza sin regla, para en la misma decision
    from regla import Regla, dispara

    nota = [float(x) for x in p1.extra["tr_nota"].split(";")]
    ch = [int(x) for x in p1.extra["tr_choque"]]
    assert dispara(Regla(aborta=1e9, persiste=2), nota, ch) == (1, 2)
