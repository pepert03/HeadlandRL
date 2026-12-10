"""Experimento 21: modelo del mundo latente (experiments/21_latente)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/21_latente"))

from entrenar import Memoria  # noqa: E402
from tdmpc import Agente, Cfg  # noqa: E402


def test_two_hot_ida_y_vuelta():
    ag = Agente(Cfg())
    v = torch.tensor([-60.0, -0.1, 0.0, 3.0, 100.0])
    th = ag.two_hot(v)
    assert torch.allclose(th.sum(-1), torch.ones(5))
    assert torch.allclose(ag.de_logits(torch.log(th + 1e-12)), v, atol=1e-3, rtol=1e-3)


def test_memoria_no_cruza_episodios():
    mem = Memoria(100, 19)
    n = 30
    corte = np.zeros(n, np.float32)
    corte[[9, 19, 29]] = 1  # tres episodios de 10 pasos
    mem.meter({"o": np.zeros((n, 19), np.float32), "o2": np.zeros((n, 19), np.float32),
               "a": np.zeros((n, 2), np.float32), "r": np.arange(n, dtype=np.float32), "fin": corte, "corte": corte})
    o, a, r, o2, fin, val = mem.muestra(500, 3, np.random.default_rng(0))
    assert o.shape == (3, 500, 19) and val.shape == (3, 500)
    r, val = r.numpy(), val.numpy()
    assert np.all(val[0] == 1)
    for b in range(500):
        for t in (1, 2):
            mismo = (r[t, b] // 10 == r[0, b] // 10) and r[t, b] == r[0, b] + t
            assert bool(val[t, b]) == bool(mismo)


def test_aprende_un_problema_de_juguete():
    """Recompensa = primera coordenada de la orden: tras aprender, la politica y el planificador la suben."""
    torch.manual_seed(0)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64)
    ag = Agente(c)
    ag.preparar()
    rng = np.random.default_rng(0)
    primera = None
    for _ in range(300):
        o = torch.from_numpy(rng.normal(size=(3, 64, 19)).astype(np.float32))
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        d = ag.actualizar(o, a, a[..., 0].clone(), o, torch.zeros(3, 64), torch.ones(3, 64))
        primera = primera or d["rew"]
    assert d["rew"] < primera
    obs = rng.normal(size=19).astype(np.float32)
    assert ag.politica(obs)[0] > 0.5
    a = ag.planificar(obs, True, explorar=False)
    assert a.shape == (2,) and np.all(np.abs(a) <= 1) and a[0] > 0.5


def test_terreno_sorteado_por_rango():
    pytest.importorskip("mujoco")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from headland_rl.envs.headland_env import HeadlandTurnEnv

    env = HeadlandTurnEnv(fisica="mujoco", terreno_rango=(0.0, 2.0))
    mus = []
    for s in range(6):
        env.reset(seed=s)
        mus.append(env.terreno.mu)
    assert len(set(mus)) > 1 and min(mus) >= 0.3 and max(mus) <= 1.0


def test_segunda_tanda_arranca_sin_cambio_y_aprende():
    torch.manual_seed(0)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64, repetir=5, residual=True, w_fin=5.0)
    ag = Agente(c)
    ag.preparar()
    z = ag.codificar(torch.randn(7, 19))
    assert torch.allclose(ag.siguiente(z, torch.rand(7, 2)), z, atol=1e-4)  # 'no cambia nada' al empezar
    rng = np.random.default_rng(0)
    for _ in range(200):
        o = torch.from_numpy(rng.normal(size=(3, 64, 19)).astype(np.float32))
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        d = ag.actualizar(o, a, a[..., 0].clone(), o, torch.zeros(3, 64), torch.ones(3, 64))
    assert np.isfinite(d["total"]) and ag.politica(rng.normal(size=19).astype(np.float32))[0] > 0.5


def test_repetir_suma_la_recompensa_y_para_al_final():
    from entrenar import Repetir

    class Falso:
        unwrapped = None

        def __init__(self):
            self.n = 0

        def step(self, a):
            self.n += 1
            return self.n, 1.0, self.n == 7, False, {}

    env = Repetir(Falso(), 5)
    assert env.step(0)[:3] == (5, 5.0, False)
    assert env.step(0)[:3] == (7, 2.0, True)


def test_otro_tamano_y_pesos_en_procesador(tmp_path):
    # el aprendiz puede ir en tarjeta grafica y con capas mayores; lo que publica se carga siempre en procesador
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    ag = Agente(Cfg(latent=64, hidden=64, repetir=5, residual=True, w_fin=5.0)).to(disp)
    ag.preparar()
    mem = Memoria(200, 19)
    rng = np.random.default_rng(0)
    mem.meter({"o": rng.normal(size=(150, 19)), "a": rng.uniform(-1, 1, (150, 2)), "r": rng.normal(size=150),
               "o2": rng.normal(size=(150, 19)), "fin": np.zeros(150), "corte": np.zeros(150)})
    lote = mem.muestra(32, 3, rng, disp)
    assert lote[0].device.type == disp
    assert np.isfinite(ag.actualizar(*lote)["total"])
    p = ag.pesos()
    assert all(v.device.type == "cpu" for v in p["modelo"].values())
    torch.save(p, tmp_path / "m.pt")
    otro = Agente.cargar(str(tmp_path / "m.pt"))
    assert otro.cfg.latent == 64
    assert otro.planificar(np.zeros(19, np.float32), True, explorar=False).shape == (2,)


# ---------------------------------------------------------------- experimento 29: memoria en lugar del filtro
def test_traza_en_ejes_del_vehiculo():
    from tdmpc import SUB, TRAZA, traza

    # avanza 0,1 m por paso mirando hacia +y: en ejes del vehiculo es avance puro, sin desvio
    e = [(0.0, 0.1 * i, np.pi / 2, 0.8, 0.3) for i in range(SUB + 1)]
    f = traza(e, np.array([0.5, -0.2]), -1)
    assert f.shape == (TRAZA,)
    assert np.allclose(f[0:5], [1.0, 0.0, 0.0, 0.8, 0.5], atol=1e-6)
    assert np.allclose(f[5 * SUB:], [0.5, -0.2, -1.0, 1.0, 1.0])
    corta = traza(e[:3], np.zeros(2), 1)  # el episodio acabo a los 2 pasos
    assert np.allclose(corta[10:25], 0) and corta[5 * SUB + 3] == pytest.approx(2 / SUB)


def test_memoria_da_la_misma_ventana_que_al_conducir():
    from tdmpc import TRAZA

    K, n = 4, 30
    mem = Memoria(100, 19, K)
    corte = np.zeros(n, np.float32)
    corte[[9, 19, 29]] = 1  # tres episodios de 10 decisiones
    m = np.zeros((n, TRAZA), np.float32)
    m[:, 0] = np.arange(n) + 1  # cada fila lleva su numero
    mem.meter({"o": np.zeros((n, 19), np.float32), "o2": np.zeros((n, 19), np.float32),
               "a": np.zeros((n, 2), np.float32), "r": np.arange(n, dtype=np.float32), "fin": corte, "corte": corte,
               "m": m, "paso": np.arange(n, dtype=np.float32) % 10})
    lote = mem.muestra(300, 3, np.random.default_rng(0))
    assert len(lote) == 7
    r, val, h = lote[2].numpy(), lote[5].numpy(), lote[6].numpy()
    assert h.shape == (300, K + 3, TRAZA)
    for b in range(300):
        i = int(r[0, b])  # indice de la transicion
        ini = 10 * (i // 10)
        antes = [j + 1 for j in range(max(ini, i - K), i)]
        assert list(h[b, :K, 0]) == [0.0] * (K - len(antes)) + antes  # lo que llevaba visto al decidir
        for s in range(3):  # despues, las decisiones de la propia secuencia mientras siga el episodio
            if val[s, b]:
                assert h[b, K + s, 0] == i + s + 1


def test_modelo_con_memoria_no_ve_el_vehiculo_y_usa_la_memoria():
    from tdmpc import TRAZA

    torch.manual_seed(0)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64, repetir=5, residual=True,
            w_fin=5.0, mem=6, w_aux=1.0)
    ag = Agente(c)
    ag.preparar()
    o = torch.randn(5, 19)
    h = torch.randn(5, 6, TRAZA)
    o_otro = o.clone()
    o_otro[:, 15:19] = torch.rand(5, 4)
    assert torch.allclose(ag.codificar(o, h), ag.codificar(o_otro, h))  # los 4 parametros estan tapados
    assert not torch.allclose(ag.codificar(o, h), ag.codificar(o, torch.randn(5, 6, TRAZA)))
    # la salida auxiliar aprende a leer de la memoria un 'vehiculo' que solo esta en ella
    rng = np.random.default_rng(0)
    primera = None
    for _ in range(300):
        ob = torch.from_numpy(rng.normal(size=(3, 64, 19)).astype(np.float32))
        veh = torch.from_numpy(rng.uniform(0, 1, size=(64, 4)).astype(np.float32))
        ob[0, :, 15:19] = veh
        hh = torch.zeros(64, 6 + 3, TRAZA)
        hh[:, :, :4] = veh[:, None, :]
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        d = ag.actualizar(ob, a, a[..., 0].clone(), ob, torch.zeros(3, 64), torch.ones(3, 64), hh)
        primera = primera or d["aux"]
    assert np.isfinite(d["total"]) and d["aux"] < 0.5 * primera
    obs = rng.normal(size=19).astype(np.float32)
    hist = np.zeros((6, TRAZA), np.float32)
    assert ag.planificar(obs, True, explorar=False, hist=hist).shape == (2,)
    assert ag.politica(obs, hist=hist).shape == (2,) and ag.vehiculo_estimado(hist).shape == (4,)


def test_modelo_con_memoria_conduce_en_el_examen(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    raiz = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(raiz / "src"))
    from headland_rl.config import build_env, load_config
    from latente import make_policy
    from tdmpc import TRAZA

    monkeypatch.chdir(raiz)
    torch.manual_seed(0)
    c = dict(hidden=32, latent=32, repetir=5, residual=True, w_fin=5.0, mem=8, w_aux=1.0)
    for s in range(2):
        torch.save(Agente(Cfg(**c)).pesos(), tmp_path / f"m{s}.pt")
    env = build_env(load_config("configs/train_lat_mj.yaml"))
    import os

    rel = os.path.relpath(tmp_path, raiz).replace("\\", "/")  # modelo:opciones no admite los ':' de C:/...
    for spec in (f"{rel}/m0.pt:plan=0", f"{rel}/m0.pt+{rel}/m1.pt:plan=0:im=2:elige=min"):
        pol = make_policy(env, spec)
        obs, _ = env.reset(seed=3)
        for _ in range(23):
            obs, _, term, trunc, _ = env.step(pol(obs))
            if term or trunc:
                break
        assert pol._hist.shape == (8, TRAZA)
        assert pol._hist[-1, -1] == 1.0 and pol._hist[-4, -1] == 1.0 and pol._hist[0, -1] == 0.0  # 4 decisiones vistas
        assert "err_mem" in pol.extra


# ---------------------------------------------------------------- experimento 30: mapa en lugar de los 3 numeros
def test_memoria_guarda_los_mapas_de_cada_transicion():
    n, L = 60, 8
    mem = Memoria(100, 19, 0, L)
    rng = np.random.default_rng(0)
    g = rng.integers(0, 256, size=(n + 1, L, L)).astype(np.uint8)  # el mapa antes de cada decision y el del final
    corte = np.zeros(n)
    corte[[19, 39, 59]] = 1.0
    o = np.zeros((n, 19))
    o[:, 0] = np.arange(n)
    mem.meter({"o": o, "a": np.zeros((n, 2)), "r": np.zeros(n), "o2": o, "fin": corte, "corte": corte,
               "g": g[:-1], "g2": g[1:]})
    lote = mem.muestra(200, 3, np.random.default_rng(1))
    assert len(lote) == 9 and lote[6] is None  # sin memoria de decisiones: hueco, y despues los dos mapas
    g0, g2 = lote[7], lote[8]
    assert g0.shape == (200, L, L) and g2.shape == (3, 200, L, L) and g0.dtype == torch.uint8
    i0 = lote[0][0, :, 0].long().numpy()
    val = lote[5].numpy()
    for b, i in enumerate(i0):
        assert (g0[b].numpy() == g[i]).all()
        for s in range(3):
            if val[s, b]:
                assert (g2[s, b].numpy() == g[i + s + 1]).all()


def test_modelo_con_mapa_no_ve_los_numeros_del_vinedo_y_usa_el_mapa():
    torch.manual_seed(0)
    # ritmo de aprendizaje x10 y codificador a la par: con los de serie aprende igual (correlacion 0,999), pero
    # necesita unas 4 000 actualizaciones en lugar de 800 (medido el 8 dic 2026)
    c = Cfg(hidden=32, latent=32, n_samples=64, n_pi=8, n_elite=8, iters=2, batch=64, repetir=5, residual=True,
            w_fin=5.0, mapa=32, lr=3e-3, enc_lr_scale=1.0)
    ag = Agente(c)
    ag.preparar()
    assert any(p is q for p in ag.vis.parameters() for q in ag.opt.param_groups[0]["params"])  # la vista aprende
    o = torch.randn(5, 19)
    g = torch.randint(0, 256, (5, 32, 32), dtype=torch.uint8)
    o_otro = o.clone()
    o_otro[:, 12:15] = torch.rand(5, 3)
    assert torch.allclose(ag.codificar(o, mapa=g), ag.codificar(o_otro, mapa=g))  # los 3 numeros estan tapados
    assert not torch.allclose(ag.codificar(o, mapa=g), ag.codificar(o, mapa=255 - g))
    o_otro[:, 15:19] += 1.0
    assert not torch.allclose(ag.codificar(o, mapa=g), ag.codificar(o_otro, mapa=g))  # el vehiculo si lo ve
    # aprende una recompensa que solo se puede saber mirando el mapa: a que altura esta el borde. Dentro de cada
    # secuencia ni la observacion ni el mapa cambian: si cambiaran al azar, la consistencia latente ensenaria al
    # codificador a no mirarlos (no se puede predecir lo que es puro azar)
    rng = np.random.default_rng(0)

    def lote():
        ob = torch.from_numpy(np.tile(rng.normal(size=(1, 64, 19)), (3, 1, 1)).astype(np.float32))
        nivel = rng.uniform(0, 1, size=(64, 1, 1))
        filas = np.arange(32)[None, :, None] / 32.0  # ocupado por encima de la fila `nivel`, como un borde
        gg = torch.from_numpy(np.broadcast_to((filas > nivel).astype(np.uint8) * 255, (64, 32, 32)).copy())
        a = torch.from_numpy(rng.uniform(-1, 1, size=(3, 64, 2)).astype(np.float32))
        r = torch.from_numpy(np.tile(4.0 * nivel[:, 0, 0] - 2.0, (3, 1)).astype(np.float32))
        return ob, a, r, gg

    for _ in range(800):
        ob, a, r, gg = lote()
        d = ag.actualizar(ob, a, r, ob, torch.zeros(3, 64), torch.ones(3, 64), None, gg, gg.expand(3, -1, -1, -1))
    assert np.isfinite(d["total"])
    ob, a, r, gg = lote()
    with torch.no_grad():
        pred = ag.recompensa(ag.codificar(ob[0], mapa=gg), a[0])
    corr = float(np.corrcoef(pred.numpy(), r[0].numpy())[0, 1])
    assert corr > 0.9, corr  # sin mirar el mapa seria 0
    obs = rng.normal(size=19).astype(np.float32)
    mapa = np.zeros((32, 32), np.uint8)
    assert ag.planificar(obs, True, explorar=False, mapa=mapa).shape == (2,)
    assert ag.politica(obs, mapa=mapa).shape == (2,)
    # con mapa y memoria a la vez, cada cosa tapa lo suyo
    from tdmpc import TRAZA

    dos = Agente(Cfg(hidden=32, latent=32, mapa=32, mem=4))
    z = dos.codificar(o, torch.randn(5, 4, TRAZA), mapa=g)
    assert z.shape == (5, 32) and torch.isfinite(z).all()


def test_modelo_con_mapa_conduce_en_el_examen(tmp_path, monkeypatch):
    pytest.importorskip("mujoco")
    raiz = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(raiz / "src"))
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.mapa import mapa_local
    from latente import make_policy

    monkeypatch.chdir(raiz)
    torch.manual_seed(0)
    c = dict(hidden=32, latent=32, repetir=5, residual=True, w_fin=5.0, mapa=32)
    for s in range(2):
        torch.save(Agente(Cfg(**c)).pesos(), tmp_path / f"m{s}.pt")
    env = build_env(load_config("configs/train_lat_mj.yaml"))
    import os

    rel = os.path.relpath(tmp_path, raiz).replace("\\", "/")
    for spec in (f"{rel}/m0.pt:plan=0", f"{rel}/m0.pt", f"{rel}/m0.pt+{rel}/m1.pt:plan=0:im=2:elige=min"):
        pol = make_policy(env, spec)
        obs, _ = env.reset(seed=3)
        b = env.unwrapped
        for k in range(11):
            antes = b._state[:3].copy()
            obs, _, term, trunc, _ = env.step(pol(obs))
            if k % 5 == 0:  # en cada decision ve el mapa de donde esta de verdad
                assert (pol._g == mapa_local(*antes, b.params.crop)).all()
            if term or trunc:
                break
        assert pol._g.shape == (32, 32) and 0 < pol._g.mean() < 255
