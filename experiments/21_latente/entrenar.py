"""Entrena el modelo del mundo latente (tdmpc.py) en MuJoCo: un aprendiz y varios conductores en paralelo.

  uv run python experiments/21_latente/entrenar.py --seed 0 --horas 5.3 --nucleos 32
  -> runs/latente21/seed_0/{modelo.pt, punto.pt, pesos.pt, progreso.csv, datos/*.npz}

Los conductores (procesos) recogen episodios con los pesos mas recientes y los dejan en `datos/`; el aprendiz los
lee, aprende y publica pesos nuevos cada minuto. Todo va por ficheros: se puede cortar y reanudar (`punto.pt`).

Tipos de conductor:
  plan   planifica en el latente con ruido; la mitad de los episodios empieza a mitad del camino guia
  demo   una politica E_pert (semilla al azar por episodio) con ruido de orden; tras 150 000 pasos pasa a 'plan'
  eval   planifica sin ruido desde la salida real: la curva de aprendizaje

Experimento 32 (entrenar sin el camino guia de Hybrid A*): `--salidas meta` cambia las salidas a mitad del camino
guia por poses a las que se llega conduciendo al azar desde la meta (`salida_desde_meta`), y `--demo 0` quita las
demostraciones. El premio sin camino guia va en la configuracion (`configs/train_lat_mj_c6e.yaml`).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

CAMPOS = ("o", "a", "r", "o2", "fin", "corte")
# experimento 29: fila de memoria de cada decision (tdmpc.traza) y cuantas decisiones llevaba el episodio
CAMPOS_MEM = ("m", "paso")
# experimento 30: mapa local de ocupacion (headland_rl/envs/mapa.py) antes y despues de cada decision, de 0 a 255
CAMPOS_MAPA = ("g", "g2")


class Repetir:
    """Mantiene cada orden k pasos del simulador (segunda tanda): una decision = k pasos, recompensa sumada.
    Con `pf` (experimento 25), el filtro de particulas observa cada paso del simulador, como en el examen."""

    def __init__(self, env, k: int, pf=None):
        self.env, self.k, self.unwrapped, self.pf = env, int(k), env.unwrapped, pf
        self.estados, self.marcha = [], 1  # lo medido en la ultima decision, para la memoria (experimento 29)

    def reset(self, **kw):
        return self.env.reset(**kw)

    def step(self, a):
        total = 0.0
        b = self.unwrapped
        mide = b is not None and hasattr(b, "estado_medido")
        self.estados, self.marcha = ([b.estado_medido()], int(b._gear)) if mide else ([], 1)
        for _ in range(self.k):
            if self.pf is not None:
                s0, g0 = b.estado_medido(), int(b._gear)
            obs, r, term, trunc, info = self.env.step(a)
            if mide:
                self.estados.append(b.estado_medido())
            if self.pf is not None:
                self.pf.observar(s0, g0, np.asarray(a, float), b.estado_medido())
            total += r
            if term or trunc:
                break
        return obs, total, term, trunc, info


def salida_desde_meta(env, rng, max_tramos: int = 5, max_dec: int = 24, k: int = 5, lejos: float = 0.5):
    """Experimento 32: una salida a mitad de maniobra sin camino guia. Coloca el vehiculo en la meta de un escenario
    de la biblioteca y lo conduce al azar, en el mismo simulador del entrenamiento, de 1 a `max_tramos` tramos; la
    pose en la que acaba es la salida.
    - Cada tramo dura de 6 a `max_dec` decisiones de `k` pasos, en un sentido y a una velocidad sorteados.
    - El volante se sortea y se mantiene; cambia en 1 de cada 5 decisiones.
    - Si una decision acaba en choque, se deshace (el vehiculo vuelve, parado, a donde estaba antes de ella) y se
      sortea otro volante; a los 3 choques seguidos el tramo termina.
    - El primer tramo es marcha atras: a la meta se llega de frente, asi que lo anterior a llegar es justo eso.
    No usa planificador ni ecuaciones del vehiculo: a donde se llega desde la meta se puede, en principio, volver.
    Devuelve (escenario, pose) o None si no se ha alejado `lejos` metros de la meta.
    Hay que llamar despues a env.reset(options={"scenario": escenario, "start": pose})."""
    from headland_rl.envs.geometry import goal_pose, pose_errors

    base = env.unwrapped
    dentro = env.env if isinstance(env, Repetir) else env  # sin agrupar pasos: aqui llegar a la meta no corta nada
    i = int(base._lib_pool[rng.integers(len(base._lib_pool))])
    meta = goal_pose(base._library.get(i)[0])
    dentro.reset(options={"scenario": i, "start": meta})
    pose = meta
    for tramo in range(int(rng.integers(1, max_tramos + 1))):
        v = float(rng.uniform(0.5, 1.0)) * (-1.0 if tramo == 0 or rng.random() < 0.5 else 1.0)
        giro, fallos = float(rng.uniform(-1, 1)), 0
        for _ in range(int(rng.integers(6, max_dec + 1))):
            if rng.random() < 0.2:
                giro = float(rng.uniform(-1, 1))
            a = np.array([v, giro], dtype=np.float32)
            choque = trunc = False
            for _ in range(k):
                *_, trunc, info = dentro.step(a)
                choque = bool(info["collided"])
                if choque or trunc:
                    break
            if choque or trunc:
                dentro.reset(options={"scenario": i, "start": pose})
                giro, fallos = float(rng.uniform(-1, 1)), fallos + 1
                if fallos == 3:
                    break
            else:
                pose, fallos = base._state[:3].copy(), 0
    if pose_errors(pose, meta)[0] < lejos:
        return None
    return i, pose


def _guardar(ruta: Path, **datos) -> None:
    tmp = ruta.with_suffix(".tmp")  # sin .npz: el aprendiz solo lee ficheros terminados
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **datos)
    os.replace(tmp, ruta)


# ---------------------------------------------------------------------- conductores
def conductor(k: int, tipo: str, carpeta: str, config: str, seed: int, demos: list[str], paso_fichero: int,
              demo_pasos: int = 150_000, repetir: int = 1, mu: str = "real", mapa: int = 0,
              salidas: str = "guia") -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from headland_rl.config import build_env, load_config
    from headland_rl.envs.mapa import mapa_local
    from tdmpc import TRAZA, Agente, traza

    carpeta = Path(carpeta)
    rng = np.random.default_rng([seed, 7, k])
    torch.manual_seed(int(rng.integers(2 ** 31)))
    env = build_env(load_config(config), seed=int(rng.integers(2 ** 31)))
    base = env.unwrapped
    pf = None
    if mu == "filtro":
        # experimento 25: el modelo recibe (y guarda en los datos) el vehiculo que estima el filtro de la octava
        # ronda, con sus ajustes de siempre, en lugar del real. Las politicas de demostracion siguen viendo el real
        sys.path.insert(0, str(RAIZ / "experiments/10_rollout"))
        from identificador import FiltroVehiculo

        pf = FiltroVehiculo(base.dt, base.fixed_vehicle.v_max, base.fixed_vehicle.v_rev_max, base.ranges, n=512,
                            semilla=int(rng.integers(2 ** 31)))

    def estimado(o: np.ndarray) -> np.ndarray:
        if mu == "centro":  # experimento 29, variante ciega: nunca ve el vehiculo
            o = np.array(o, dtype=np.float32)
            o[15:19] = 0.5
            return o
        if pf is None:
            return o
        o = np.array(o, dtype=np.float32)
        o[15:19] = np.clip(pf.media_vehiculo(), 0.0, 1.0)
        return o

    def ver() -> np.ndarray:
        # lo que hay alrededor del vehiculo, donde esta de verdad (un sensor que ve las filas no depende de la
        # posicion que se crea tener)
        return mapa_local(*base._state[:3], base.params.crop, n=mapa)

    campos = CAMPOS + CAMPOS_MEM + (CAMPOS_MAPA if mapa else ())
    env = Repetir(env, repetir, pf)
    if tipo != "eval":
        # mitad de los episodios desde la salida real y mitad desde un punto al azar del camino guia, con las
        # tolerancias, la velocidad y el cambio de marcha reales. Con salidas="meta" (experimento 32) el camino
        # guia no se usa: esa mitad sale de `salida_desde_meta`
        base.set_curriculum(1.0, 1.0)
        base._frontier_p = 0.5 if salidas == "guia" else 1.0
    politicas = {}
    agente, version, visto = None, -1, 0.0
    pesos = carpeta / "pesos.pt"
    lote = {c: [] for c in campos}
    eps, n_fich, n_lote, n_total = [], 0, 0, 0
    while not (carpeta / "FIN").exists():
        if tipo == "demo" and n_total >= demo_pasos:
            # las demostraciones son una semilla (son mucho mas rapidas de recoger que planificar y, sin tope,
            # llenarian la memoria): cumplido el cupo, este conductor pasa a planificar como los demas
            tipo, politicas = "plan", {}
        if tipo != "demo" and pesos.exists() and pesos.stat().st_mtime > visto:
            try:
                visto = pesos.stat().st_mtime
                agente = Agente.cargar(str(pesos))
                version = int(torch.load(str(pesos), map_location="cpu", weights_only=False).get("version", 0))
            except Exception as e:  # el aprendiz lo estaba sustituyendo: se reintenta en el episodio siguiente
                print(f"[conductor {k}] pesos no leidos: {e}", flush=True)
        if tipo == "eval" and agente is None:
            time.sleep(5)
            continue
        sem = salida_desde_meta(env, rng, k=repetir) if tipo != "eval" and salidas == "meta" and rng.random() < 0.5 else None
        obs_real, _ = env.reset() if sem is None else env.reset(options={"scenario": sem[0], "start": sem[1]})
        if pf is not None:
            pf.reset()
            pf.v_lim, pf.vr_lim = base.params.vehicle.v_max, base.params.vehicle.v_rev_max
        obs = estimado(obs_real)
        g = ver() if mapa else None
        pol, sigma = None, 0.0
        if tipo == "demo":
            ruta = demos[int(rng.integers(len(demos)))]
            if ruta not in politicas:
                from stable_baselines3 import PPO

                politicas[ruta] = PPO.load(ruta, device="cpu")
            pol, sigma = politicas[ruta], float(rng.choice([0.0, 0.1, 0.2, 0.4]))
        a_azar, queda = np.zeros(2, dtype=np.float32), 0
        real = bool(base._at_frontier) and sem is None
        t, fin_ep, ret = 0, False, 0.0
        K = agente.cfg.mem if agente is not None else 0
        hist = np.zeros((max(K, 1), TRAZA), dtype=np.float32)
        while not fin_ep:
            if pol is not None:
                a = pol.predict(obs_real, deterministic=True)[0] + sigma * rng.normal(size=2)
            elif agente is not None:
                a = agente.planificar(obs, t == 0, explorar=(tipo != "eval"), hist=hist if K else None, mapa=g)
            else:
                # antes de los primeros pesos: ordenes al azar mantenidas un rato (cambiar de signo en cada paso
                # deja el vehiculo parado por el cambio de marcha)
                if queda == 0:
                    a_azar, queda = rng.uniform(-1, 1, size=2).astype(np.float32), int(rng.integers(5, 25))
                a, queda = a_azar, queda - 1
            a = np.clip(np.asarray(a, dtype=np.float32), -1, 1)
            obs_real, r, term, trunc, info = env.step(a)
            if pf is not None:
                pf.rejuvenecer()
            obs2 = estimado(obs_real)
            fila = traza(env.estados, a, env.marcha)
            hist = np.roll(hist, -1, axis=0)
            hist[-1] = fila
            g2 = ver() if mapa else None
            for c, v in zip(campos, (obs, a, r, obs2, float(term), 1.0, fila, float(t), g, g2)):
                lote[c].append(v)
            lote["corte"][-1] = float(term or trunc)
            obs, g, fin_ep, t, ret = obs2, g2, term or trunc, t + 1, ret + r
        eps.append((int(info["success"] and not info["collided"]), int(info["collided"]), int(real), t, ret, version))
        n_lote += t
        n_total += t
        if n_lote >= paso_fichero:
            _guardar(carpeta / "datos" / f"c{k:02d}_{tipo}_{int(time.time())}_{n_fich:05d}.npz",
                     **{c: np.asarray(v, dtype=np.uint8 if c in CAMPOS_MAPA else np.float32)
                        for c, v in lote.items()},
                     eps=np.asarray(eps, dtype=np.float64))
            lote = {c: [] for c in campos}
            eps, n_fich, n_lote = [], n_fich + 1, 0


# ---------------------------------------------------------------------- memoria
class Memoria:
    """Transiciones en anillo. Las secuencias no cruzan finales de episodio: `val` las corta."""

    def __init__(self, cap: int, obs_dim: int, mem: int = 0, mapa: int = 0):
        from tdmpc import TRAZA

        self.cap, self.n, self.i, self.mem, self.mapa = cap, 0, 0, mem, mapa
        if mem:
            self.m = np.zeros((cap, TRAZA), np.float32)
            self.paso = np.zeros(cap, np.float32)
        if mapa:  # 1 octeto por celda: con 32 x 32 celdas, 2 kB por transicion
            self.g = np.zeros((cap, mapa, mapa), np.uint8)
            self.g2 = np.zeros((cap, mapa, mapa), np.uint8)
        self.o = np.zeros((cap, obs_dim), np.float32)
        self.o2 = np.zeros((cap, obs_dim), np.float32)
        self.a = np.zeros((cap, 2), np.float32)
        self.r = np.zeros(cap, np.float32)
        self.fin = np.zeros(cap, np.float32)
        self.corte = np.ones(cap, np.float32)

    def meter(self, d) -> None:
        m = len(d["r"])
        idx = (self.i + np.arange(m)) % self.cap
        for c in CAMPOS + (CAMPOS_MEM if self.mem else ()) + (CAMPOS_MAPA if self.mapa else ()):
            getattr(self, c)[idx] = d[c]
        self.i, self.n = int((self.i + m) % self.cap), min(self.n + m, self.cap)

    def _ventana(self, idx0, H: int):
        """Memoria de las secuencias que empiezan en las transiciones `idx0` (B,): las `mem` filas anteriores a la
        observacion de partida (a cero las de antes del principio del episodio) y las H de la propia secuencia."""
        rel = np.arange(-self.mem, H)  # (mem + H,): la mas antigua primero
        v = self.m[(idx0[:, None] + rel) % self.cap]
        v[-rel[None, :] > self.paso[idx0][:, None]] = 0.0
        return v

    def muestra(self, B: int, H: int, rng, disp: str = "cpu"):
        import torch

        i0 = rng.integers(self.n, size=B)
        idx = (i0[None, :] + np.arange(H)[:, None]) % self.cap  # (H, B)
        corte = self.corte[idx]
        val = np.ones_like(corte)
        val[1:] = np.cumprod(1.0 - corte[:-1], axis=0)
        t = lambda x: torch.from_numpy(x).to(disp, non_blocking=True)  # noqa: E731
        base = (t(self.o[idx]), t(self.a[idx]), t(self.r[idx]), t(self.o2[idx]), t(self.fin[idx]), t(val))
        if not (self.mem or self.mapa):
            return base
        h = t(self._ventana(idx[0], H)) if self.mem else None
        if not self.mapa:
            return base + (h,)
        return base + (h, t(self.g[idx[0]]), t(self.g2[idx]))


# ---------------------------------------------------------------------- aprendiz
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/train_lat_mj.yaml")
    ap.add_argument("--raiz", default="runs/latente21")
    ap.add_argument("--horas", type=float, default=5.3)
    ap.add_argument("--nucleos", type=int, default=32)
    ap.add_argument("--hilos", type=int, default=8, help="hilos del aprendiz; el resto de nucleos son conductores")
    ap.add_argument("--demo", type=int, default=3, help="conductores que empiezan dando demostraciones")
    ap.add_argument("--capacidad", type=int, default=3_000_000)
    ap.add_argument("--semilla-pasos", type=int, default=20_000, help="pasos en memoria antes de empezar a aprender")
    ap.add_argument("--paso-fichero", type=int, default=2000)
    ap.add_argument("--tanda", type=int, default=1, choices=[1, 2], help="2 = segunda tanda del README")
    ap.add_argument("--dispositivo", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="donde aprende el aprendiz; los conductores van siempre en procesador")
    ap.add_argument("--ancho", type=int, default=128, help="tamano del latente y de las capas (TD-MPC2: 512)")
    ap.add_argument("--max-act", type=int, default=0, help="parar tras tantas actualizaciones (pruebas)")
    ap.add_argument("--mu", default="real", choices=["real", "filtro", "centro"],
                    help="filtro = el modelo recibe el vehiculo estimado por el filtro de particulas (exp. 25); "
                         "centro = no recibe nada del vehiculo (exp. 29, variante ciega)")
    ap.add_argument("--mem", type=int, default=0,
                    help="experimento 29: decisiones anteriores que ve el codificador en lugar de los 4 parametros "
                         "del vehiculo (0 = sin memoria)")
    ap.add_argument("--aux", type=float, default=0.0,
                    help="con --mem: peso de la salida auxiliar que predice el vehiculo real desde la memoria")
    ap.add_argument("--mapa", type=int, default=0,
                    help="experimento 30: lado en celdas del mapa local de ocupacion que ve el codificador en lugar "
                         "de los 3 numeros del vinedo (0 = sin mapa; 32 = 16 m x 16 m con celdas de 0,5 m)")
    ap.add_argument("--demos", default="runs/E_pert/seed_*/best_model.zip",
                    help="politicas que dan las demostraciones del principio (patrones separados por comas)")
    ap.add_argument("--salidas", default="guia", choices=["guia", "meta"],
                    help="de donde sale la mitad de los episodios que no empieza en la salida real: guia = un punto "
                         "del camino guia de Hybrid A*; meta = conduciendo al azar desde la meta (experimento 32)")
    args = ap.parse_args()
    t_ini = time.time()

    import multiprocessing as mp

    import torch

    from tdmpc import Agente, Cfg

    torch.set_num_threads(args.hilos)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng([args.seed, 21])
    out = Path(args.raiz) / f"seed_{args.seed}"
    (out / "datos").mkdir(parents=True, exist_ok=True)
    (out / "FIN").unlink(missing_ok=True)

    disp = args.dispositivo
    if disp == "auto":
        disp = "cuda" if torch.cuda.is_available() else "cpu"
    if disp == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--dispositivo cuda, pero este torch no ve ninguna tarjeta grafica")
    if args.mem and args.mu != "real":
        raise SystemExit("--mem va con --mu real: la memoria sustituye al filtro")
    tam = dict(latent=args.ancho, hidden=args.ancho, mem=args.mem, w_aux=args.aux if args.mem else 0.0,
               mapa=args.mapa)
    cfg = Cfg(**tam) if args.tanda == 1 else Cfg(repetir=5, gamma=0.995 ** 5, residual=True, w_fin=5.0, **tam)
    demo_pasos = 150_000 if args.tanda == 1 else 60_000
    agente = Agente(cfg).to(disp)
    agente.preparar()
    n_act, pasos, horas_prev, vistos = 0, 0, 0.0, set()
    punto = out / "punto.pt"
    if punto.exists():  # reanudar
        d = torch.load(punto, map_location="cpu", weights_only=False)
        agente.load_state_dict(d["modelo"])
        agente.opt.load_state_dict(d["opt"])
        agente.opt_pi.load_state_dict(d["opt_pi"])
        agente.escala.v = d["escala"]
        n_act, pasos, horas_prev = d["n_act"], d["pasos"], d["horas"]
        print(f"[aprendiz] reanuda: {n_act} actualizaciones, {pasos} pasos, {horas_prev:.2f} h", flush=True)
    mem = Memoria(args.capacidad, agente.cfg.obs_dim, agente.cfg.mem, agente.cfg.mapa)
    # al reanudar, la memoria se rehace con los ficheros mas recientes (sin volver a contarlos)
    viejos = sorted(glob.glob(str(out / "datos" / "*.npz")), key=os.path.getmtime)
    lleno = 0
    for f in reversed(viejos):
        if lleno >= args.capacidad:
            vistos.add(f)
            continue
        lleno += len(np.load(f)["r"])
    for f in viejos:
        if f not in vistos:
            mem.meter(np.load(f))
            vistos.add(f)

    def publicar() -> None:
        tmp = out / "pesos.tmp"
        torch.save({**agente.pesos(), "version": n_act}, tmp)
        os.replace(tmp, out / "pesos.pt")

    if n_act > 0:
        publicar()
    demos = sorted(f for patron in args.demos.split(",") for f in glob.glob(str(RAIZ / patron)))
    n_cond = max(args.nucleos - args.hilos, 2)
    n_demo = min(args.demo, n_cond - 2) if demos else 0
    tipos = ["eval"] + ["demo"] * n_demo + ["plan"] * (n_cond - 1 - n_demo)
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=conductor, args=(k, t, str(out), args.config, args.seed * 1000 + int(time.time()) % 997,
                                                 demos, args.paso_fichero, demo_pasos, cfg.repetir, args.mu, cfg.mapa,
                                                 args.salidas),
                         daemon=True)
             for k, t in enumerate(tipos)]
    for p in procs:
        p.start()
    print(f"[aprendiz] {len(procs)} conductores ({tipos.count('plan')} plan, {n_demo} demo, 1 eval), "
          f"{args.hilos} hilos, aprendiz en {disp}, ancho {args.ancho}, salidas {args.salidas}", flush=True)

    nuevo = not (out / "progreso.csv").exists()
    fcsv = open(out / "progreso.csv", "a", newline="")
    wcsv = csv.writer(fcsv)
    if nuevo:
        wcsv.writerow(["horas", "actualizaciones", "pasos", "tipo", "episodios", "exito", "choque", "exito_real",
                       "n_real", "retorno", "perdida", "cons", "rew", "val", "term", "q", "escala"])
    acum = {t: [] for t in ("plan", "demo", "eval")}
    perd: list[dict] = []
    t_pub = t_log = t_punto = time.time()

    def leer() -> None:
        nonlocal pasos
        # solo se mira la fecha de los ficheros nuevos (medido: fechar 3 000 ficheros en el disco de red cuesta
        # 0,5 s la primera vez y 0,01 s despues, asi que no era un freno; se deja por orden)
        nuevos = [f for f in glob.glob(str(out / "datos" / "*.npz")) if f not in vistos]
        for f in sorted(nuevos, key=os.path.getmtime):
            vistos.add(f)
            try:
                d = np.load(f)
                mem.meter(d)
                pasos += len(d["r"])
                acum[Path(f).name.split("_")[1]].extend(d["eps"].tolist())
            except Exception as e:
                print(f"[aprendiz] {f}: {e}", flush=True)

    def horas() -> float:
        return horas_prev + (time.time() - t_ini) / 3600.0

    def guardar_punto() -> None:
        tmp = out / "punto.tmp"
        torch.save({"modelo": agente.state_dict(), "opt": agente.opt.state_dict(),
                    "opt_pi": agente.opt_pi.state_dict(), "escala": agente.escala.v, "n_act": n_act, "pasos": pasos,
                    "horas": horas()}, tmp)
        os.replace(tmp, punto)

    c = agente.cfg
    t_leer = 0.0
    while (time.time() - t_ini) / 3600.0 < args.horas and not (args.max_act and n_act >= args.max_act):
        if time.time() - t_leer > 3.0:
            leer()
            t_leer = time.time()
        if mem.n < args.semilla_pasos:
            time.sleep(2)
            leer()
            continue
        perd.append(agente.actualizar(*mem.muestra(c.batch, c.horizon, rng, disp)))
        n_act += 1
        ahora = time.time()
        # los primeros pesos se publican enseguida: los conductores dejan de dar ordenes al azar
        if ahora - t_pub > 60 or not (out / "pesos.pt").exists():
            publicar()
            t_pub = ahora
        if ahora - t_punto > 900:
            guardar_punto()
            t_punto = ahora
        if ahora - t_log > 600:
            m = {k: float(np.mean([p[k] for p in perd])) for k in perd[0]} if perd else {}
            for tipo, e in acum.items():
                if not e:
                    continue
                e = np.asarray(e)
                real = e[e[:, 2] == 1]
                wcsv.writerow([f"{horas():.3f}", n_act, pasos, tipo, len(e), f"{e[:, 0].mean():.4f}",
                               f"{e[:, 1].mean():.4f}", f"{real[:, 0].mean():.4f}" if len(real) else "", len(real),
                               f"{e[:, 4].mean():.2f}"] + [f"{m.get(k, float('nan')):.4f}" for k in
                                                           ("total", "cons", "rew", "val", "term", "q", "escala")])
            fcsv.flush()
            ev = np.asarray(acum["eval"]) if acum["eval"] else np.zeros((0, 6))
            print(f"[aprendiz] {horas():.2f} h, {n_act} act., {pasos} pasos, eval {len(ev)} ep. "
                  f"exito {ev[:, 0].mean() if len(ev) else float('nan'):.3f}, perdida {m.get('total', 0):.3f}",
                  flush=True)
            acum = {t: [] for t in acum}
            perd, t_log = [], ahora

    (out / "FIN").write_text("fin")
    guardar_punto()
    publicar()
    torch.save({**agente.pesos(), "version": n_act, "pasos": pasos, "horas": horas()}, out / "modelo.pt")
    print(f"[aprendiz] fin: {n_act} actualizaciones, {pasos} pasos, {horas():.2f} h -> {out / 'modelo.pt'}", flush=True)
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()


if __name__ == "__main__":
    main()
