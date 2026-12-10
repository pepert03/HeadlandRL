"""Rollout: F_pert imagina antes de actuar (experimento 10).

Cada `cada` pasos, el simulador interno parte del estado actual del vehiculo e imagina hasta el final de
la maniobra (o `horizonte` pasos) que pasaria con cada candidata. El simulador usa el mapa del vinedo y el
vehiculo que estima el alumno, sin dinamica no modelada. Las candidatas son:
  - las politicas E_pert de la reserva, la propia primero, cada una con la estimacion del alumno;
  - (ruido=N) la propia con N perturbaciones de la orden durante `ventana` pasos;
  - (parar=1) frenar y quedarse parado.
Se conduce con la mejor hasta la siguiente decision. Orden de preferencia: exito > tiempo agotado > choque.
Entre exitos gana la de mas holgura a los limites; entre tiempos agotados, la que acaba mas cerca; entre
choques, la que choca mas tarde. Se mantiene la actual si no es peor que la mejor en mas de `histeresis`.
Es el rollout con varias politicas base de Bertsekas: con un modelo exacto nunca es peor que la mejor de
ellas sola (propiedad de mejora del coste).

Con oraculo=1, el simulador usa el vehiculo real y las politicas reciben los parametros reales (E_pert).
Sirve como techo: nivel 0 = modelo exacto. `modelo` cambia solo el simulador interno (las politicas siguen
recibiendo lo que diga `oraculo`): 'alumno' (estimado), 'real' (vehiculo real) o 'real_un' (vehiculo real y su
dinamica no modelada). Asi se separa que parte del techo viene de imaginar con el vehiculo correcto.
Con modelo='filtro', el vehiculo del simulador lo identifica mientras conduce un filtro de particulas
(identificador.py): se imagina con el mas probable y, con hipotesis=M, tambien con M muestras del posterior.
Con recup=1, cuando lo mejor seria parar se imaginan tambien maniobras de recuperacion: una orden fija
(velocidad y volante) durante unos pasos y despues una de las `recup_k` politicas mejor puntuadas.

  uv run python scripts/evaluate_regimes.py --config configs/train_F_pert.yaml --unmodeled-level 0 --workers 16 \
      --model "rollout:runs/F_pert/seed_0/student_best.pt:maestros=todos:cada=5" --outdir runs/rollout/todos/seed_0/nivel_0
"""
from __future__ import annotations

import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from simulador import CHOQUE, D_ABS, EXITO, VIVO, Actores, SimLote  # noqa: E402

VEH_FILAS = ("L", "delta_max", "tau_v", "tau_delta")  # vehiculo propio de cada hipotesis (filtro)
# maniobras de recuperacion: (velocidad, volante) normalizados, constantes durante T pasos
MANIOBRAS = [(v, d, T) for v in (-1.0, 1.0) for d in (-1.0, 0.0, 1.0) for T in (10, 20, 30)]
CONJUNTOS = {"todas": MANIOBRAS,  # 18: adelante o atras, volante a un lado, recto o al otro, 1, 2 o 3 s
             "atras": [m for m in MANIOBRAS if m[0] < 0],  # 9: solo marcha atras
             "atras23": [m for m in MANIOBRAS if m[0] < 0 and m[2] >= 20]}  # 6: marcha atras de 2 o 3 s
# al empezar (inicio=1): avanzar con el volante hacia el lado contrario al destino durante 1,5, 2,5 o 3,5 s y
# despues seguir con una politica. Es la apertura de un giro "en bombilla", que ninguna politica hace sola.
CONTRARIO = [(1.0, 1.0, T) for T in (15, 25, 35)]

from headland_rl.adaptation import BASE_DIM, PRIV_DIM, load_student  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402
from headland_rl.envs.unmodeled import UnmodeledDynamics, sample_unmodeled  # noqa: E402


def maestros(student_path: str, cuales: str, sub: str | None = None, extra: str | None = None) -> list[str]:
    """Rutas de las politicas de la reserva, la del alumno primero: 'propio', 'todos' o '0,3,5' (semillas del
    oraculo del alumno), seguido opcionalmente de '+<condicion>' para anadir sus 10 semillas
    (p. ej. 'todos+E_pert_arma+E_pert_largo'; misma observacion y misma red que E_pert).
    extra: politicas sueltas (.zip, separadas por '+') que se anaden al final (p. ej. la red destilada de 64).
    sub: 's<semilla>n<tamano>', un subconjunto al azar de la reserva (la propia y tamano - 1 de las demas), para
    medir cuanto depende el resultado de que politicas haya en ella."""
    own = torch.load(student_path, map_location="cpu", weights_only=False)["meta"]["teacher"]
    partes = cuales.split("+")
    if partes[0] == "propio":
        seeds = []
    else:
        seeds = range(10) if partes[0] == "todos" else [int(k) for k in partes[0].split(",")]
    otros = [re.sub(r"seed_\d+", f"seed_{k}", own) for k in seeds]
    out = [own] + [p for p in otros if p != own]
    for cond in partes[1:]:
        out += [re.sub(r"runs/[^/]+/seed_\d+", f"runs/{cond}/seed_{k}", own) for k in range(10)]
    if extra:
        out += extra.split("+")
    if sub:
        m = re.fullmatch(r"s(\d+)n(\d+)", sub)
        resto = out[1:]
        idx = np.random.default_rng(int(m[1])).choice(len(resto), size=int(m[2]) - 1, replace=False)
        out = [out[0]] + [resto[i] for i in sorted(idx)]
    return out


class RolloutPolicy:
    def __init__(self, env, student_path: str, cuales: str = "propio", cada: int = 5, oraculo: int = 0,
                 parar: bool = True, ruido: int = 0, sigma: float = 0.3, ventana: int = 20, horizonte: int = 300,
                 histeresis: float = 0.05, ruido_base: str = "propia", hipotesis: int = 0, nivel_hip: float = 0.5,
                 filtro: int = 0, modelo: str | None = None, mu_pol: str = "alumno", particulas: int = 512,
                 recup: int = 0, recup_k: int = 8, recup_cada: int = 1, maniobras: str = "todas",
                 sens: float = 0.0, mu_clip: int = 0, sub: str | None = None, extra: str | None = None,
                 lat: str | None = None,
                 propia: str | None = None, perezoso: float = 0.0, prudente: int = 0, tramos: int = 0,
                 w_cambio: float = 0.0, inicio: int = 0, residuo: int = 0, techo: int = 0, res_muestras: int = 0,
                 base: str | None = None, gps_pos: float = 0.0, gps_ret: float = 0.0, quorum: int = 0,
                 quorum_parado: int = 0, posible: str | None = None, pos_uq: float = 0.0, pos_q: int = 4,
                 pos_uv: float = 0.0, base_cin: int = 1):
        """oraculo: 0 = vehiculo estimado por el alumno; 1 = vehiculo real; 2 = vehiculo real y tambien su
        dinamica no modelada (modelo interno exacto). ruido_base: politica que se perturba ('propia' o la
        'actual'). hipotesis: ademas del vehiculo nominal, M vehiculos con dinamica no modelada muestreada (nivel
        `nivel_hip`, el del entrenamiento) en cada episodio; cada candidata se puntua con la media. filtro=k: con
        hipotesis, solo las k mejores con el vehiculo nominal (mas la actual y parar) se imaginan con las demas;
        asi caben reservas grandes en el tiempo de una decision. modelo: vehiculo del simulador interno
        ('alumno', 'real', 'real_un' o 'filtro'); por defecto, el que corresponde a `oraculo` (0, 1 y 2).
        mu_pol: lo que reciben las politicas como vehiculo, la estimacion del alumno o la media del filtro.
        recup: maniobras de recuperacion (del conjunto `maniobras` de CONJUNTOS, cada una seguida de las recup_k
        politicas mejor puntuadas) cuando lo elegido seria parar; como mucho una vez cada `recup_cada` decisiones
        mientras siga parado. sens: nivel de ruido de los sensores que el filtro da por sabido (1 = NOMINAL_SENSOR,
        la hoja de datos; 0 = sensores exactos, como hasta ahora). No es el ruido real del episodio, que el
        planificador no conoce: es lo que se le dice al filtro para que no confunda ruido con vehiculo."""
        from stable_baselines3 import PPO

        self.env, self.base = env, env.unwrapped
        self.f = load_student(student_path, True)
        paths = maestros(student_path, cuales, sub, extra)
        self.ppo = [self.f.teacher] + [PPO.load(p, device="cpu") for p in paths[1:]]
        if propia:  # la politica con la que se empieza (candidata 0) es otra, p. ej. la red destilada
            self.ppo[0] = PPO.load(propia, device="cpu")
        self.actores = Actores(self.ppo)
        # experimento 26: politicas del modelo del mundo latente (experiments/21_latente, .pt separados por '+')
        # como candidatas al final de la reserva. Reciben la misma observacion que las demas (con el vehiculo
        # del filtro recortado a [0, 1], como en su entrenamiento) y mantienen cada orden `repetir` pasos
        self.n_ppo, self.lat, self._lat_a = len(self.ppo), [], None
        if lat:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "21_latente"))
            from tdmpc import Agente

            self.lat = [Agente.cargar(r) for r in lat.split("+")]
            self.lat_rep = int(self.lat[0].cfg.repetir)
        self.cada, self.oraculo, self.parar = int(cada), int(oraculo), bool(parar)
        self.ruido, self.sigma, self.ventana = int(ruido), float(sigma), int(ventana)
        self.horizonte, self.histeresis = int(horizonte), float(histeresis)
        assert ruido_base in ("propia", "actual")
        self.ruido_base, self.hipotesis, self.nivel_hip = ruido_base, int(hipotesis), float(nivel_hip)
        self.filtro = int(filtro)
        self.modelo = modelo or ("alumno", "real", "real_un")[self.oraculo]
        assert self.modelo in ("alumno", "real", "real_un", "filtro")
        assert mu_pol in ("alumno", "filtro") and (mu_pol == "alumno" or self.modelo == "filtro")
        self.mu_pol = mu_pol
        # mu_clip=1: el vehiculo del filtro se recorta a los rangos de entrenamiento antes de darselo a las
        # politicas (como se hace con el oraculo); el simulador interno sigue usando el vehiculo sin recortar
        self.mu_clip = bool(int(mu_clip))
        # Opciones del 17 de noviembre (todas apagadas por defecto: el planificador de la quinta ronda no cambia).
        # perezoso=x: si lo que se esta haciendo sigue acabando bien con TODOS los vehiculos imaginados y con al
        #   menos x metros de holgura, no se imagina ninguna otra candidata en esa decision.
        # prudente=1: cada candidata se puntua con su peor vehiculo imaginado, no con la media.
        # tramos=n: un exito con mas de n tramos vale 0,5 menos (sigue valiendo mas que no llegar);
        #   w_cambio: ademas, cada cambio de marcha resta esto (desempata a favor de maniobras mas cortas).
        # inicio=1: en la primera decision se prueban tambien las aperturas CONTRARIO.
        # residuo=1: el simulador interno anade lo que el filtro no explica del movimiento, aprendido sin
        #   etiquetas del error de prediccion durante el episodio (FiltroVehiculo.residuo)
        self.residuo = bool(int(residuo))
        assert not self.residuo or self.modelo == "filtro"
        # techo=1 (experimento 16): se imagina con el vehiculo REAL y toda su dinamica (la no modelada y la
        #   reservada), sin correccion aprendida. Mide cuanto ganaria el planificador con un modelo interno
        #   perfecto. El filtro sigue en marcha y sigue dando el vehiculo a las politicas, como siempre.
        self.techo = bool(int(techo))
        assert not self.techo or self.modelo == "filtro"
        # res_muestras=1 (experimento 16): con residuo=1, los vehiculos imaginados (menos el primero) llevan cada
        #   uno una muestra de la correccion aprendida en lugar de su media: imaginar refleja cuanto se sabe de ella.
        self.res_muestras = bool(int(res_muestras))
        assert not self.res_muestras or ((self.residuo or base) and self.hipotesis > 0)
        # base=<npz> (experimento 16): la correccion aprendida usa la base de experiments/16_modelo_hibrido (las
        #   funciones a mano mas las de una red entrenada antes de conducir) y corrige tambien la respuesta de la
        #   velocidad y del volante. Sustituye a la de residuo=1.
        # gps_pos=x y gps_ret=x (experimento 16, parte D): lo que se le declara al planificador del error de
        #   localizacion, en multiplos de NOMINAL_GPS (como `sens` con el ruido de los sensores).
        #   gps_pos: los vehiculos imaginados (menos el primero) parten de posiciones desplazadas un error tipico
        #   (por parejas opuestas, nuevas en cada decision): un plan que solo cabe si la posicion es exacta ya no
        #   puntua como seguro. gps_ret: la pose medida llega con retraso; se adelanta ese tiempo antes de imaginar.
        from headland_rl.envs.reservada import NOMINAL_GPS

        self.gps_sigma = float(gps_pos) * NOMINAL_GPS.bias_std
        self.gps_ret = int(round(float(gps_ret) * NOMINAL_GPS.delay_steps))
        assert self.gps_sigma == 0 or (self.modelo == "filtro" and self.hipotesis > 0)
        # quorum=q (experimento 17): un plan solo vale como exito si acaba bien con al menos q de los vehiculos
        #   imaginados; si no, sus exitos puntuan 0,5, por debajo de quedarse parado. Hoy basta la media: un plan
        #   que acaba bien con 3 de 5 se sigue. quorum_parado=1: solo se exige al decidir estando parado (para
        #   arrancar o volver a arrancar), no en marcha.
        self.quorum, self.quorum_parado = int(quorum), bool(int(quorum_parado))
        assert self.quorum <= 1 + self.hipotesis
        # posible=<npz> (experimento 19): modelo aprendido de si la maniobra se puede hacer, dados el mapa y el
        #   vehiculo. En cada decision se promedia sobre los vehiculos del filtro. Por debajo de pos_uq se exige un
        #   quorum de pos_q vehiculos imaginados (prudencia solo donde la maniobra parece imposible); por debajo de
        #   pos_uv no se intenta: se frena y se espera parado.
        self.pos_uq, self.pos_q, self.pos_uv = float(pos_uq), int(pos_q), float(pos_uv)
        self.posible = None
        if posible:
            assert self.modelo == "filtro" and (self.pos_uq <= 0 or self.pos_q <= 1 + self.hipotesis)
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "19_posible"))
            from posible import Posible

            self.posible = Posible.cargar(posible)
        self.p_pos = 1.0
        self.base_ap = None
        if base:
            assert self.modelo == "filtro"
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "16_modelo_hibrido"))
            from base import Base

            # base_cin=0 (experimento 18): de la base aprendida solo se usa la parte de los actuadores (velocidad
            #   y volante); el desplazamiento y el giro se corrigen con las funciones a mano, como hoy
            self.base_ap = Base.cargar(base, self.base.dt, self.base.fixed_vehicle.v_max, cin=bool(int(base_cin)))
        self.res = None
        self.perezoso, self.prudente = float(perezoso), bool(int(prudente))
        self.tramos, self.w_cambio, self.inicio = int(tramos), float(w_cambio), bool(int(inicio))
        self.recup, self.recup_k, self.recup_cada = int(recup), int(recup_k), max(int(recup_cada), 1)
        self.maniobras = CONJUNTOS[maniobras]
        self.pf = None
        if self.modelo == "filtro":
            from identificador import FiltroVehiculo

            b = self.base
            from headland_rl.envs.reservada import NOMINAL_SENSOR

            self.pf = FiltroVehiculo(b.dt, b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max, b.ranges, n=particulas,
                                     ruido=NOMINAL_SENSOR.scaled(float(sens)).as_tuple_si() if sens else None)
        self.extra: dict = {}  # columnas de episodes.csv (evaluate_regimes.run_episode)

    # ------------------------------------------------------------------ estimacion y modelo interno
    def _mu(self, obs: np.ndarray) -> np.ndarray:
        """Parametros normalizados que reciben las politicas: los reales (oraculo) o la estimacion del alumno
        con la geometria del mapa."""
        obs = np.asarray(obs, np.float32)
        if self.oraculo:
            return obs[BASE_DIM:BASE_DIM + PRIV_DIM].copy()
        mu = self.f.estimate(obs[None])[0].astype(np.float32)
        self.mu_alumno = mu.copy()
        if self.mu_pol == "filtro":
            m = self.pf.media_vehiculo()
            mu[3:7] = np.clip(m, 0.0, 1.0) if self.mu_clip else m
        return mu

    def _params(self, mu: np.ndarray) -> EpisodeParams:
        """Modelo interno: el mapa real y el vehiculo real (modelo 'real' o 'real_un') o el estimado."""
        b = self.base
        crop = CropParams(**vars(b.params.crop))
        if self.modelo != "alumno":
            return EpisodeParams(vehicle=b.params.vehicle, crop=crop)
        r, fv = b.ranges, b.fixed_vehicle
        den = [lo + float(m) * (hi - lo) for (lo, hi), m in
               zip([r.L, r.delta_max_deg, r.tau_v, r.tau_delta], mu[3:7])]
        veh = VehicleParams(**{**vars(fv), "L": den[0], "delta_max_deg": den[1], "tau_v": den[2], "tau_delta": den[3]})
        return EpisodeParams(vehicle=veh, crop=crop)

    # ------------------------------------------------------------------ episodio
    def _reset(self) -> None:
        b = self.base
        semilla = abs(hash(tuple(round(float(v), 6) for v in b.params.as_privileged_vector()))) % (2 ** 32)
        self.rng = np.random.default_rng(semilla)
        self.choice = ("pol", 0)
        self.ruido_sel: np.ndarray | None = None
        self.ruido_pol = 0  # politica a la que se suma la perturbacion elegida
        self.t_plan = 0
        self.n_planes = self.n_cambios = 0
        self.pasos_otra = self.pasos_parado = self.pasos_lat = 0
        self.t_plan_s = 0.0
        self.pred_exito_0 = -1  # lo que preveia el primer plan para la propia (1 exito, 0 no)
        self.rec_sel = None  # maniobra de recuperacion en curso: (v, volante, pasos, politica despues)
        self.t_rec = 0
        self.n_recup = self.pasos_recup = 0
        self.n_perezosos = self.n_ini = 0  # decisiones resueltas sin imaginar alternativas; aperturas elegidas
        self.p_pos, self.n_veto, self.n_prud = 1.0, 0, 0  # modelo de lo posible: ultima probabilidad y decisiones
        self.res = None
        self.ultima_recup = -10 ** 9  # decision en la que se imaginaron recuperaciones por ultima vez
        self.enviadas: list = []  # ultimas acciones enviadas (alimentan el retardo en las hipotesis)
        self._paso_anotado = -1  # paso del entorno cuya accion ya esta en `enviadas`
        self.previo = None  # (estado, marcha, accion) del paso anterior, para el filtro
        self.mu_alumno = None
        if self.pf is not None:
            self.pf.rng = np.random.default_rng(semilla + 1)
            self.pf.reset()
            # velocidades maximas del vehiculo del episodio (ficha del vehiculo; pueden no ser las del Twizy)
            self.pf.v_lim, self.pf.vr_lim = b.params.vehicle.v_max, b.params.vehicle.v_rev_max
        # hipotesis de dinamica no modelada del episodio: la nominal y M muestreadas del nivel de entrenamiento
        # (con el filtro se renuevan en cada decision)
        self.hip = None
        if self.modelo == "real_un":
            self.hip = [b.unmodeled.as_dict()]
        elif self.hipotesis > 0 and self.pf is None:
            self.hip = [UnmodeledDynamics().as_dict()] + [sample_unmodeled(self.rng, self.nivel_hip).as_dict()
                                                         for _ in range(self.hipotesis)]
        self._extra()

    def _extra(self) -> None:
        b = self.base
        n = b._steps + 1  # pasos decididos hasta ahora, este incluido
        self.extra = {"planes": self.n_planes, "cambios": self.n_cambios,
                      "frac_otra": self.pasos_otra / n, "frac_lat": self.pasos_lat / n, "frac_parado": self.pasos_parado / n,
                      "ms_plan": 1000 * self.t_plan_s / max(self.n_planes, 1), "pred_exito_0": self.pred_exito_0}
        if self.recup:
            self.extra["recups"] = self.n_recup
            self.extra["frac_recup"] = self.pasos_recup / n
        if self.residuo:
            w = self.res if self.res is not None else np.zeros(7)
            self.extra["res_avance"], self.extra["res_deriva"] = float(w[0]), float(np.hypot(w[2], w[3]))
            self.extra["res_rumbo"] = float(w[4])
        if self.perezoso > 0:
            self.extra["frac_perezoso"] = self.n_perezosos / max(self.n_planes, 1)
        if self.inicio:
            self.extra["apertura"] = self.n_ini
        if self.posible is not None:
            self.extra["p_posible"] = self.p_pos
            self.extra["frac_veto"] = self.n_veto / max(self.n_planes, 1)
            self.extra["frac_prudente"] = self.n_prud / max(self.n_planes, 1)
        if self.pf is not None:  # error de la estimacion del vehiculo (unidades del rango de entrenamiento)
            v, un, pf = b.params.vehicle, b.unmodeled, self.pf
            real = (np.array([v.L, v.delta_max_deg, v.tau_v, v.tau_delta]) - pf.lo) / pf.w
            efectiva = real.copy()  # el filtro estima la batalla efectiva L / (1 - subviraje)
            efectiva[0] = (v.L / (1.0 - un.understeer) - pf.lo[0]) / pf.w[0]
            alumno = getattr(self, "mu_alumno", None)
            self.extra["err_filtro"] = float(np.abs(pf.media_vehiculo() - efectiva).mean())
            self.extra["err_alumno"] = float(np.abs(alumno[3:7] - real).mean()) if alumno is not None else np.nan

    def _candidatas(self) -> list[tuple[str, int]]:
        c = [("pol", j) for j in range(len(self.ppo) + len(self.lat))]
        c += [("ruido", r) for r in range(self.ruido)]
        if self.choice[0] in ("ruido", "cont") and self.ruido_sel is not None:
            c.append(("cont", 0))  # lo que queda de la perturbacion elegida antes
        if self.choice[0] == "recc":
            c.append(("recc", 0))  # lo que queda de la maniobra de recuperacion en curso
        if self.parar:
            c.append(("parar", 0))
        return c

    def _simular(self, mu: np.ndarray, cands: list, idx: np.ndarray, pert: np.ndarray, hips: list | None,
                 H: int, forz: np.ndarray | None = None, dur: np.ndarray | None = None,
                 devolver_sim: bool = False) -> tuple:
        """Imagina las candidatas (politica `idx`, perturbacion `pert` (K, H, 2)) con cada hipotesis de dinamica no
        modelada (None = solo el vehiculo nominal). `forz` (K, 2) y `dur` (K,): orden fija durante los primeros
        `dur` pasos (maniobras de recuperacion). Devuelve la puntuacion (K, nh) y si acaban en exito (K, nh), y
        con devolver_sim tambien el simulador al final (para pruebas).
        Puntuacion: exito (2 + holgura) > tiempo agotado o sin terminar (0,5-1) > choque (0-0,5)."""
        b = self.base
        sim = SimLote(self._params(mu), b.dt, b.max_steps, b._cur_pos, b._cur_ang, b.min_gear_time,
                      (b.fixed_vehicle.v_max, b.fixed_vehicle.v_rev_max))
        sim.res = self.res
        K = len(cands)
        nh = len(hips) if hips else 1  # filas del lote: candidata c, hipotesis h -> c * nh + h
        if hips:
            def fila(c):
                return np.tile([float(h[c]) for h in hips], K)

            un = {c: fila(c) for c in hips[0] if c not in VEH_FILAS + ("holgura", "res", "wb", "sesgo")}
            sesgo = np.tile(np.array([h["sesgo"] for h in hips]), (K, 1)) if "sesgo" in hips[0] else None
            if "wb" in hips[0]:  # correccion con base aprendida: unos coeficientes por vehiculo imaginado
                sim.gancho = self.base_ap.gancho({r: np.tile(np.stack([h["wb"][r] for h in hips]), (K, 1))
                                                 for r in hips[0]["wb"]})
            if "res" in hips[0]:  # una correccion aprendida por vehiculo imaginado (res_muestras=1)
                sim.res = np.tile(np.array([h["res"] for h in hips]), (K, 1))
            veh = {c: fila(c) for c in VEH_FILAS} if VEH_FILAS[0] in hips[0] else None
            hol = fila("holgura") if "holgura" in hips[0] else (b._bl_delta if self.modelo == "real_un" else None)
            sim.cargar(K * nh, self._estado_inicial(hips[0]), b._gear, b._gear_timer, b._time_in_gear, b._steps,
                       b._n_switches, un=un, sesgo=sesgo,
                       ordenes=np.array(self.enviadas[-3:]) if self.enviadas else None, holgura=hol, veh=veh,
                       rv=b.reservada.as_dict() if self.techo else None, rng_rv=self.rng if self.techo else None)
        else:
            sim.cargar(K, b.estado_medido(), b._gear, b._gear_timer, b._time_in_gear, b._steps, b._n_switches)
        idx, pert = np.repeat(idx, nh), np.repeat(pert, nh, axis=0)
        act = self.actores
        es_lat = idx >= self.n_ppo  # filas que conduce una politica latente
        hay_lat = bool(es_lat.any())
        if hay_lat:
            filas_lat = [(j, np.flatnonzero(idx == self.n_ppo + j)) for j in range(len(self.lat))]
            filas_lat = [(j, f) for j, f in filas_lat if len(f)]
            a_lat = np.zeros((len(idx), 2))
            idx = np.where(es_lat, 0, idx)
        W = (act.W1[idx], act.b1[idx], act.W2[idx], act.b2[idx], act.W3[idx], act.b3[idx])
        o = np.empty((K * nh, BASE_DIM + PRIV_DIM))  # observacion de las politicas: la del simulador y mu
        o[:, BASE_DIM:] = mu.astype(np.float64)
        stop = np.repeat(np.array([t == "parar" for t, _ in cands]), nh)
        hay_stop = bool(stop.any())
        hay_forz = dur is not None and bool(np.any(dur > 0))
        if hay_forz:
            forz, dur = np.repeat(forz, nh, axis=0), np.repeat(dur, nh)
        for k in range(H):
            sim.obs(out=o)
            h = np.tanh(np.einsum("ki,kij->kj", o, W[0]) + W[1])
            h = np.tanh(np.einsum("ki,kij->kj", h, W[2]) + W[3])
            a = np.minimum(np.maximum(np.einsum("ki,kij->kj", h, W[4]) + W[5] + pert[:, k], -1.0), 1.0)
            if hay_lat:
                if k == 0 or (b._steps + k) % self.lat_rep == 0:
                    for j, f in filas_lat:
                        a_lat[f] = self._orden_lat(j, o[f])
                a[es_lat] = np.minimum(np.maximum(a_lat[es_lat] + pert[es_lat, k], -1.0), 1.0)
            if hay_stop:
                a[stop, 0] = 0.0
                a[stop, 1] = np.minimum(np.maximum(sim.d[stop] / D_ABS, -1.0), 1.0)
            if hay_forz:
                m = k < dur
                a[m] = forz[m]
            sim.paso(a)
            if (sim.fin != VIVO).all():
                break
        ex, ch = sim.fin == EXITO, sim.fin == CHOQUE
        s = 1.0 - 0.5 * np.minimum(sim.dpos(), 20.0) / 20.0
        ok = 2.0 + np.minimum(sim.margen, 0.3)
        if self.tramos or self.w_cambio:
            largo = ((sim.nsw + 1) > self.tramos) if self.tramos else 0
            ok = ok - 0.5 * largo - self.w_cambio * sim.nsw
        s = np.where(ex, ok, s)
        s = np.where(ch, 0.5 * sim.n / H, s)
        if devolver_sim:
            return s.reshape(K, nh), ex.reshape(K, nh), sim
        return s.reshape(K, nh), ex.reshape(K, nh)

    def _estado_inicial(self, hip: dict) -> np.ndarray:
        """Estado del que parte la imaginacion: el medido y, si se ha declarado un retraso de la pose (gps_ret),
        la pose adelantada ese tiempo con la velocidad y el volante medidos (que no llegan con retraso)."""
        s = np.array(self.base.estado_medido(), float)
        if self.gps_ret > 0:
            t = self.gps_ret * self.base.dt
            s[0] += s[3] * np.cos(s[2]) * t
            s[1] += s[3] * np.sin(s[2]) * t
            s[2] += s[3] / float(hip["L"]) * np.tan(s[4]) * t
        return s

    def _puntuar(self, mu: np.ndarray, cands: list, idx: np.ndarray, pert: np.ndarray, forz: np.ndarray,
                 dur: np.ndarray, H: int, cur: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Nota final (K,), nota con el primer vehiculo (K,) y exito previsto con el primer vehiculo (K,)."""
        if self.filtro > 0 and self.hip and len(self.hip) > 1 and self.modelo != "real_un":
            # dos pasos: todas con el vehiculo nominal (self.hip[0]; con el filtro, el mas probable); las `filtro`
            # mejores, la actual y parar, tambien con las demas hipotesis. Solo esas son elegibles; su nota es la
            # media de todas
            s0, ex = self._simular(mu, cands, idx, pert, self.hip[:1] if self.pf is not None else None, H, forz, dur)
            s0 = s0[:, 0]
            lista = set(np.argsort(-s0, kind="stable")[:self.filtro].tolist())
            lista |= {i for i, c in enumerate(cands) if c[0] == "parar"} | ({cur} if cur is not None else set())
            lista = sorted(lista)
            s1, ex1 = self._simular(mu, [cands[i] for i in lista], idx[lista], pert[lista], self.hip[1:], H,
                                    forz[lista], dur[lista])
            s = np.full(len(cands), -np.inf)
            S = self._con_quorum(np.concatenate([s0[lista, None], s1], axis=1), np.concatenate([ex[lista], ex1], axis=1))
            s[lista] = S.min(axis=1) if self.prudente else S.mean(axis=1)
            return s, s0, ex[:, 0]
        S, ex = self._simular(mu, cands, idx, pert, self.hip, H, forz, dur)
        s0 = S[:, 0].copy()
        S = self._con_quorum(S, ex)
        return (S.min(axis=1) if self.prudente else S.mean(axis=1)), s0, ex[:, 0]

    def _con_quorum(self, S: np.ndarray, ex: np.ndarray) -> np.ndarray:
        """Notas (K, nh) tras exigir el quorum: en los planes que acaban bien con alguno de los vehiculos imaginados
        pero con menos de `quorum`, cada exito pasa a valer 0,5."""
        q = self.quorum
        if self.posible is not None and self.p_pos < self.pos_uq:
            q = max(q, self.pos_q)  # la maniobra parece imposible: se exige mas acuerdo
        if q <= 0 or ex.shape[1] < 2:
            return S
        if self.quorum_parado and q == self.quorum and abs(float(self.base.estado_medido()[3])) >= 0.05:
            return S
        sin = ex.any(axis=1) & (ex.sum(axis=1) < min(q, ex.shape[1]))
        return np.where(sin[:, None] & ex, 0.5, S)

    def _con_maniobras(self, mu: np.ndarray, cands: list, s: np.ndarray, s0: np.ndarray, H: int,
                       maniobras: list) -> tuple[list, np.ndarray]:
        """Anade a las candidatas cada maniobra (orden fija durante unos pasos) seguida de cada una de las
        `recup_k` politicas mejor puntuadas, ya puntuadas."""
        pols = [i for i, c in enumerate(cands) if c[0] == "pol"]
        top = sorted(pols, key=lambda i: -s0[i])[:self.recup_k]
        rc = [("rec", (m, cands[i][1])) for m in maniobras for i in top]
        fr = np.array([m[:2] for m, _ in (c[1] for c in rc)])
        dr = np.array([m[2] for m, _ in (c[1] for c in rc)])
        ir = np.array([j for _, j in (c[1] for c in rc)])
        sr, _, _ = self._puntuar(mu, rc, ir, np.zeros((len(rc), H, 2)), fr, dr, H, None)
        return cands + rc, np.concatenate([s, sr])

    def _planificar(self, obs: np.ndarray) -> None:
        t0 = time.perf_counter()
        b = self.base
        if self.pf is not None:  # identificar con lo visto y renovar los vehiculos que se imaginan
            self.pf.rejuvenecer()
            self.hip = self.pf.hipotesis(1 + self.hipotesis)
            if self.residuo:
                self.res = self.pf.residuo()
                if self.res_muestras:
                    # cada vehiculo imaginado lleva su propia correccion: el primero, la de siempre; los demas,
                    # muestras de lo que se sabe de ella (al empezar, de la distribucion a priori)
                    for h, r in zip(self.hip, self.pf.residuo_muestras(len(self.hip))):
                        h["res"] = r
            if self.base_ap is not None:
                from base import REG, residuos_del_filtro, varianza_del_ruido

                # como la de siempre, no se usa hasta haber visto 20 pasos; las muestras, desde el principio
                visto = residuos_del_filtro(self.pf)
                post = (self.base_ap.posterior(*visto, var_extra=varianza_del_ruido(self.pf)) if visto is not None
                        else self.base_ap.posterior(None, None, None))
                W = self.base_ap.muestras(post, len(self.hip), self.rng if self.res_muestras else None)
                if len(self.pf.acc) < 20:
                    for r in REG:
                        W[r][0 if self.res_muestras else slice(None)] = 0.0
                for i, h in enumerate(self.hip):
                    h["wb"] = {r: W[r][i] for r in REG}
                    h.pop("res", None)
                self.res = None
        if self.gps_sigma > 0 and self.hip:
            # errores de posicion supuestos: el primer vehiculo, ninguno; los demas, por parejas opuestas
            n = len(self.hip) - 1
            z = self.rng.normal(0.0, self.gps_sigma, ((n + 1) // 2, 2))
            sg = np.concatenate([z, -z])[:n]
            self.hip[0]["sesgo"] = np.zeros(2)
            for h, s in zip(self.hip[1:], sg):
                h["sesgo"] = s
        if self.techo:
            # modelo interno exacto. Las sacudidas del rumbo son al azar: si las hay, se imaginan varias veces
            v = b.params.vehicle
            exacto = {"L": v.L, "delta_max": v.delta_max, "tau_v": v.tau_v, "tau_delta": v.tau_delta,
                      **b.unmodeled.as_dict(), "holgura": b._bl_delta}
            self.hip = [exacto] * (1 + self.hipotesis if b.reservada.yaw_noise_dps > 0 else 1)
            self.res = None
        if self.posible is not None:
            self.p_pos = self.posible.prob_filtro(b.params.crop, self.pf)
            self.n_prud += int(self.p_pos < self.pos_uq)
            if self.p_pos < self.pos_uv:
                # la maniobra parece imposible: no se intenta (si ya se movia, frena y espera)
                if self.n_planes == 0:
                    self.pred_exito_0 = 0
                if self.choice != ("parar", 0):
                    self.n_cambios += 1
                self.choice = ("parar", 0)
                self.n_veto += 1
                self.n_planes += 1
                self.t_plan_s += time.perf_counter() - t0
                return
        if self.choice[0] == "recc" and b._steps - self.t_rec >= self.rec_sel[2]:
            self.choice = ("pol", self.rec_sel[3])  # la maniobra ya termino: sigue su politica
        mu = self._mu(obs)
        cands = self._candidatas()
        K = len(cands)
        H = max(min(self.horizonte, b.max_steps - b._steps), 1)
        if self.perezoso > 0 and self.choice[0] in ("pol", "recc"):
            # planificador perezoso: solo se imagina lo que se esta haciendo, con todos los vehiculos
            if self.choice[0] == "recc":
                v, d, T, j = self.rec_sel
                f1, d1, i1 = np.array([[v, d]]), np.array([T - (b._steps - self.t_rec)]), np.array([j])
            else:
                f1, d1, i1 = np.zeros((1, 2)), np.zeros(1, int), np.array([self.choice[1]])
            S1, _ = self._simular(mu, [self.choice], i1, np.zeros((1, H, 2)), self.hip, H, f1, d1)
            # (con la maniobra en duda no vale el atajo: hay que pasar por el quorum)
            if S1.min() >= 2.0 + self.perezoso and not (self.posible is not None and self.p_pos < self.pos_uq):
                if self.n_planes == 0:
                    self.pred_exito_0 = 1
                self.n_perezosos += 1
                self.n_planes += 1
                self.t_plan_s += time.perf_counter() - t0
                return
        # perturbaciones: ruido gaussiano constante por bloques de 5 pasos, solo durante la ventana
        pert = np.zeros((K, H, 2))
        forz, dur = np.zeros((K, 2)), np.zeros(K, int)
        nuevos = {}
        base_ruido = self._politica_actual() if self.ruido_base == "actual" else 0
        pol_de = {}  # politica a la que se suma cada perturbacion (o que sigue a la maniobra)
        for i, (t, _) in enumerate(cands):
            if t == "ruido":
                blo = self.rng.normal(0.0, self.sigma, ((self.ventana + 4) // 5, 2))
                nuevos[i] = np.repeat(blo, 5, axis=0)[:self.ventana]
                pert[i, :min(self.ventana, H)] = nuevos[i][:H]
                pol_de[i] = base_ruido
            elif t == "cont":
                resto = self.ruido_sel[b._steps - self.t_plan:]
                nuevos[i] = resto
                pert[i, :min(len(resto), H)] = resto[:H]
                pol_de[i] = self.ruido_pol
            elif t == "recc":
                v, d, T, j = self.rec_sel
                forz[i], dur[i], pol_de[i] = (v, d), T - (b._steps - self.t_rec), j
        idx = np.array([j if t == "pol" else pol_de.get(i, 0) for i, (t, j) in enumerate(cands)])
        cur = self._indice(cands, self.choice)
        s, s0, ex0 = self._puntuar(mu, cands, idx, pert, forz, dur, H, cur)
        if self.n_planes == 0:
            self.pred_exito_0 = int(ex0[0])
        best = int(np.argmax(s))
        sel = cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best
        if (self.recup and cands[sel][0] == "parar"
                and self.n_planes - self.ultima_recup >= self.recup_cada):
            # lo mejor seria parar: imaginar maniobras de recuperacion seguidas de las politicas mejor puntuadas
            self.ultima_recup = self.n_planes
            cands, s = self._con_maniobras(mu, cands, s, s0, H, self.maniobras)
            best = int(np.argmax(s))
            sel = cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best
        apertura = False
        if self.inicio and self.n_planes == 0:
            # primera decision: abrirse hacia el lado contrario y despues cada politica (giro en bombilla)
            n0 = len(cands)
            cands, s = self._con_maniobras(mu, cands, s, s0, H, CONTRARIO)
            best = int(np.argmax(s))
            sel = cur if (cur is not None and s[cur] >= s[best] - self.histeresis) else best
            apertura = sel >= n0
        nueva = cands[sel]
        if nueva[0] in ("ruido", "cont"):
            self.ruido_sel, self.t_plan, self.ruido_pol = nuevos[sel], b._steps, pol_de[sel]
            nueva = ("cont", 0)
        elif nueva[0] == "rec":
            m, j = nueva[1]
            self.rec_sel, self.t_rec = (*m, j), b._steps
            if apertura:
                self.n_ini += 1
            else:
                self.n_recup += 1
            nueva = ("recc", 0)
        if nueva != self.choice:
            self.n_cambios += 1
        self.choice = nueva
        self.n_planes += 1
        self.t_plan_s += time.perf_counter() - t0

    @staticmethod
    def _indice(cands, choice) -> int | None:
        for i, c in enumerate(cands):
            if c == choice:
                return i
        return None

    def _orden_lat(self, j: int, o: np.ndarray) -> np.ndarray:
        """Orden (n, 2) de la politica latente j para las observaciones o (n, 19)."""
        import torch

        o = np.array(o, dtype=np.float32)
        o[:, BASE_DIM:] = np.clip(o[:, BASE_DIM:], 0.0, 1.0)
        ag = self.lat[j]
        with torch.no_grad():
            return ag.actuar_pi(ag.codificar(torch.from_numpy(o)), False)[0].numpy().astype(np.float64)

    def _politica_actual(self) -> int:
        t, j = self.choice
        if t == "recc":
            return self.rec_sel[3]
        return j if t == "pol" else (self.ruido_pol if t == "cont" else 0)

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        b = self.base
        if b._steps == 0:
            self._reset()
        if self.pf is not None and self.previo is not None:
            t0 = time.perf_counter()
            self.pf.observar(*self.previo, b.estado_medido())
            self.t_plan_s += time.perf_counter() - t0
        if b._steps % self.cada == 0:
            self._planificar(obs)
        t, j = self.choice
        if t == "parar":
            self.pasos_parado += 1
            a = np.array([0.0, np.clip(b.estado_medido()[4] / D_ABS, -1, 1)], np.float32)
        elif t == "recc" and b._steps - self.t_rec < self.rec_sel[2]:
            self.pasos_recup += 1
            a = np.array(self.rec_sel[:2], np.float32)
        else:
            mu = self._mu(obs)
            o = np.concatenate([np.asarray(obs, np.float32)[:BASE_DIM], mu])[None]
            jp = self._politica_actual()
            if jp >= self.n_ppo:
                # politica latente: decide cada `repetir` pasos y mantiene la orden entre medias
                if self._lat_a is None or self._lat_a[0] != jp or b._steps % self.lat_rep == 0:
                    self._lat_a = (jp, self._orden_lat(jp - self.n_ppo, o)[0].astype(np.float32))
                a = self._lat_a[1].copy()
                self.pasos_lat += 1
            else:
                self._lat_a = None
                a = self.ppo[jp].predict(o, deterministic=True)[0][0]
            if t == "cont":
                k = b._steps - self.t_plan
                if k < len(self.ruido_sel):
                    a = np.clip(a + self.ruido_sel[k], -1.0, 1.0).astype(np.float32)
            if not (t == "pol" and j == 0):
                self.pasos_otra += 1
        self.ejecutada(a)
        self._extra()
        return a

    def ejecutada(self, a: np.ndarray) -> None:
        """Anota la accion que se envia de verdad al vehiculo en este paso. __call__ anota la suya; si conduce otro
        (el alumno, al destilar el planificador), hay que llamarla despues con la accion ejecutada, para que el
        retardo imaginado y el filtro usen lo que el vehiculo recibio."""
        b = self.base
        a = np.clip(np.asarray(a, np.float64).reshape(-1), -1.0, 1.0)
        if self._paso_anotado == b._steps and self.enviadas:
            self.enviadas[-1] = a
        else:
            self.enviadas = (self.enviadas + [a])[-3:]
            self._paso_anotado = b._steps
        if self.pf is not None:
            self.previo = (b.estado_medido(), int(b._gear), self.enviadas[-1])


def make_policy(env, spec: str) -> RolloutPolicy:
    """spec = '<alumno .pt>[:maestros=propio|todos|0,3,5][:cada=n][:oraculo=0|1|2][:parar=0|1][:ruido=n]
    [:sigma=x][:ventana=n][:horizonte=n][:histeresis=x][:ruido_base=propia|actual][:hipotesis=M][:nivel_hip=x]
    [:filtro=k][:modelo=alumno|real|real_un|filtro][:mu_pol=alumno|filtro][:particulas=n][:recup=0|1]
    [:recup_k=n][:recup_cada=n][:maniobras=todas|atras|atras23][:sens=x][:mu_clip=0|1][:sub=s<semilla>n<tamano>][:extra=<zip>+<zip>][:lat=<pt>+<pt>]
    [:propia=<zip>][:perezoso=x][:prudente=0|1][:tramos=n][:w_cambio=x][:inicio=0|1][:residuo=0|1][:techo=0|1][:res_muestras=0|1][:base=<npz>]
    [:gps_pos=x][:gps_ret=x][:quorum=q][:quorum_parado=0|1][:posible=<npz>][:pos_uq=x][:pos_q=q][:pos_uv=x]
    [:base_cin=0|1]'."""
    parts = spec.split(":")
    kw = dict(p.split("=", 1) for p in parts[1:])
    return RolloutPolicy(env, parts[0], cuales=kw.get("maestros", "propio"), cada=int(kw.get("cada", 5)),
                         oraculo=int(kw.get("oraculo", "0")), parar=kw.get("parar", "1") == "1",
                         ruido=int(kw.get("ruido", 0)), sigma=float(kw.get("sigma", 0.3)),
                         ventana=int(kw.get("ventana", 20)), horizonte=int(kw.get("horizonte", 300)),
                         histeresis=float(kw.get("histeresis", 0.05)), ruido_base=kw.get("ruido_base", "propia"),
                         hipotesis=int(kw.get("hipotesis", 0)), nivel_hip=float(kw.get("nivel_hip", 0.5)),
                         filtro=int(kw.get("filtro", 0)), modelo=kw.get("modelo"), mu_pol=kw.get("mu_pol", "alumno"),
                         particulas=int(kw.get("particulas", 512)), recup=int(kw.get("recup", 0)),
                         recup_k=int(kw.get("recup_k", 8)), recup_cada=int(kw.get("recup_cada", 1)),
                         maniobras=kw.get("maniobras", "todas"), sens=float(kw.get("sens", 0)),
                         mu_clip=int(kw.get("mu_clip", 0)), sub=kw.get("sub"), extra=kw.get("extra"), lat=kw.get("lat"),
                         propia=kw.get("propia"), perezoso=float(kw.get("perezoso", 0)),
                         prudente=int(kw.get("prudente", 0)), tramos=int(kw.get("tramos", 0)),
                         w_cambio=float(kw.get("w_cambio", 0)), inicio=int(kw.get("inicio", 0)),
                         residuo=int(kw.get("residuo", 0)), techo=int(kw.get("techo", 0)),
                         res_muestras=int(kw.get("res_muestras", 0)), base=kw.get("base"),
                         gps_pos=float(kw.get("gps_pos", 0)), gps_ret=float(kw.get("gps_ret", 0)),
                         quorum=int(kw.get("quorum", 0)), quorum_parado=int(kw.get("quorum_parado", 0)),
                         posible=kw.get("posible"), pos_uq=float(kw.get("pos_uq", 0)), pos_q=int(kw.get("pos_q", 4)),
                         pos_uv=float(kw.get("pos_uv", 0)), base_cin=int(kw.get("base_cin", 1)))
