"""Otra fisica para el mismo vehiculo: MuJoCo en lugar del modelo de bicicleta (experimento 20).

El entorno de siempre mueve el vehiculo con un modelo cinematico escrito a mano, y el planificador imagina con ese
mismo modelo: por construccion casi coinciden. Aqui el vehiculo es un solido con cuatro ruedas que ruedan y
deslizan sobre el suelo en un motor de fisica ajeno (MuJoCo): direccion Ackermann en las dos ruedas delanteras,
traccion en las traseras con par limitado, masa e inercia, agarre finito y pendiente. Nada de esto esta en el
modelo interno del planificador ni se uso para entrenar las politicas.

Lo que NO cambia: el mapa, las colisiones, la logica del cambio de marcha, el retardo y la zona muerta de la orden,
y la respuesta de primer orden de los lazos de bajo nivel (tau_v, tau_delta), que aqui es la consigna que siguen
los servos. El estado que ve el entorno es el de siempre: eje trasero (x, y), rumbo, velocidad que marcan las
ruedas traseras y angulo de direccion equivalente de bicicleta.

Magnitudes del vehiculo (aproximadas, de la ficha del Renault Twizy 80; no hay medidas del vehiculo del CAR):
unos 560 kg con sensores, ruedas de 0,28 m de radio, 57 N m de par motor con reduccion 9,23 (263 N m por rueda).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

RADIO, ANCHO_RUEDA, MASA, MASA_RUEDA, PAR_RUEDA = 0.28, 0.07, 520.0, 10.0, 263.0
PASO = 0.002  # paso de integracion [s]


@dataclass
class Terreno:
    mu: float = 1.0  # agarre rueda-suelo
    pendiente_deg: float = 0.0  # inclinacion del terreno
    dir_deg: float = 0.0  # hacia donde baja (0 = +x, 90 = +y)
    rodadura: float = 0.0  # resistencia a rodar de cada rueda [N m]

    def as_dict(self) -> dict:
        return {"mu": self.mu, "pendiente_deg": self.pendiente_deg, "dir_deg": self.dir_deg, "rodadura": self.rodadura}


FAMILIAS = ("campo", "barro", "ladera")


def sample_terreno(rng: np.random.Generator, nivel: float, familia: str = "campo") -> Terreno:
    """nivel 0: suelo firme y llano. nivel 1: campo (agarre 0,5-0,9, hasta 6 grados de pendiente). nivel 2: campo
    dificil (agarre 0,3-0,6, 4-10 grados). Entre medias se interpola.

    Experimento 34, terrenos que ningun entrenamiento ha visto (el nivel no se usa; el entrenamiento sortea el
    nivel entre 0 y 2: agarre 0,3-1,0 y hasta 10 grados):
      barro   agarre 0,18-0,28 (menos que nunca), casi llano (0-2 grados)
      ladera  pendiente de 11-15 grados (mas que nunca), con buen agarre (0,75-1,0)
    Los dos se pueden conducir: con traccion trasera y la mitad del peso atras, el vehiculo sube mientras
    0,5 * agarre supere a la pendiente mas la resistencia a rodar, y aqui lo supera con margen."""
    assert familia in FAMILIAS, familia
    if familia != "campo":
        mu, pen = ((rng.uniform(0.18, 0.28), rng.uniform(0.0, 2.0)) if familia == "barro"
                   else (rng.uniform(0.75, 1.0), rng.uniform(11.0, 15.0)))
        return Terreno(mu=float(mu), pendiente_deg=float(pen), dir_deg=float(rng.uniform(0.0, 360.0)),
                       rodadura=float(rng.uniform(0.0, 8.0)))
    n = max(float(nivel), 0.0)
    if n == 0.0:
        return Terreno()
    f = min(n, 2.0) - 1.0  # -1..1: de firme a dificil pasando por campo
    if f <= 0:
        mu = rng.uniform(1.0 - 0.5 * n, 1.0 - 0.1 * n)
        pen = rng.uniform(0.0, 6.0 * n)
    else:
        mu = rng.uniform(0.5 - 0.2 * f, 0.9 - 0.3 * f)
        pen = rng.uniform(4.0 * f, 6.0 + 4.0 * f)
    return Terreno(mu=float(mu), pendiente_deg=float(pen), dir_deg=float(rng.uniform(0.0, 360.0)),
                   rodadura=float(rng.uniform(0.0, 8.0 * min(n, 2.0))))


def _xml(L: float, via: float, mu: float, rodadura: float, escena: str = "", largo: tuple = (0.315, 0.315), ancho: float = 1.23) -> str:
    r, w = RADIO, ANCHO_RUEDA
    rueda = (f'<geom type="cylinder" size="{r} {w}" euler="90 0 0" mass="{MASA_RUEDA}" '
             f'friction="{mu} 0.005 0.0001" condim="3" rgba="0.12 0.12 0.12 1"/>')
    # carroceria: solo para verla (no choca ni pesa; las colisiones con el vinedo las comprueba el entorno)
    lx = 0.5 * (largo[0] + L + largo[1])
    caja = (f'<geom type="box" size="{lx} {0.5 * ancho - 0.09} 0.2" pos="{lx - largo[1]} 0 0.25" contype="0" '
            f'conaffinity="0" rgba="0.2 0.45 0.85 1"/>'
            f'<geom type="box" size="{0.45 * lx} {0.5 * ancho - 0.2} 0.28" pos="{0.8 * lx - largo[1]} 0 0.72" contype="0" '
            f'conaffinity="0" rgba="0.75 0.85 0.95 0.7"/>')
    giro = f'damping="0.5" frictionloss="{rodadura}" armature="0.3"'
    return f"""
<mujoco model="vehiculo">
  <option timestep="{PASO}" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/><global offwidth="1280" offheight="800"/></visual>
  <worldbody>
    <geom name="suelo" type="plane" size="0 0 1" friction="{mu} 0.005 0.0001" condim="3" rgba="0.62 0.52 0.38 1"/>
    {escena}
    <body name="chasis" pos="0 0 {r}">
      <freejoint name="libre"/>
      <inertial pos="{0.45 * L} 0 0.25" mass="{MASA}" diaginertia="120 300 350"/>
      {caja}
      <body name="tl" pos="0 {via / 2} 0"><joint name="tl_giro" type="hinge" axis="0 1 0" {giro}/>{rueda}</body>
      <body name="tr" pos="0 {-via / 2} 0"><joint name="tr_giro" type="hinge" axis="0 1 0" {giro}/>{rueda}</body>
      <body name="dl_dir" pos="{L} {via / 2} 0">
        <joint name="dl_dir" type="hinge" axis="0 0 1" range="-60 60" limited="true" damping="40" armature="2"/>
        <inertial pos="0 0 0" mass="3" diaginertia="0.1 0.1 0.1"/>
        <body name="dl"><joint name="dl_giro" type="hinge" axis="0 1 0" {giro}/>{rueda}</body>
      </body>
      <body name="dr_dir" pos="{L} {-via / 2} 0">
        <joint name="dr_dir" type="hinge" axis="0 0 1" range="-60 60" limited="true" damping="40" armature="2"/>
        <inertial pos="0 0 0" mass="3" diaginertia="0.1 0.1 0.1"/>
        <body name="dr"><joint name="dr_giro" type="hinge" axis="0 1 0" {giro}/>{rueda}</body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="dir_l" joint="dl_dir" kp="6000" forcerange="-800 800"/>
    <position name="dir_r" joint="dr_dir" kp="6000" forcerange="-800 800"/>
    <velocity name="mot_l" joint="tl_giro" kv="8000" forcerange="{-PAR_RUEDA} {PAR_RUEDA}"/>
    <velocity name="mot_r" joint="tr_giro" kv="8000" forcerange="{-PAR_RUEDA} {PAR_RUEDA}"/>
  </actuator>
</mujoco>"""


class FisicaMuJoCo:
    """El vehiculo de un episodio en MuJoCo. `mover` avanza un paso del entorno (dt) y devuelve el estado."""

    def __init__(self, vehicle, terreno: Terreno, dt: float, escena: str = "", reservada=None):
        import mujoco

        self.mj = mujoco
        # experimento 34: dinamica reservada de los actuadores (envs/reservada.py) sobre esta fisica. Ruedas
        # descentradas (lo que se mide es el volante, no las ruedas), actuador de direccion con velocidad maxima
        # y avance distinto del que marcan las ruedas. El tope de giro recortado lo aplica el entorno. La deriva
        # y las sacudidas del rumbo no se aplican: aqui las pone el terreno
        r = reservada if reservada is not None and reservada.active() else None
        self.off = math.radians(r.steer_offset_deg) if r else 0.0
        self.gan = 1.0 + (r.speed_gain if r else 0.0)
        self.tope_d = math.radians(r.steer_rate_deg_s) * PASO if r and r.steer_rate_deg_s > 0 else 0.0
        self.L, self.via = float(vehicle.L), float(vehicle.width) - 2 * ANCHO_RUEDA
        self.terreno, self.dt = terreno, float(dt)
        self.n_sub = max(int(round(dt / PASO)), 1)
        self.m = mujoco.MjModel.from_xml_string(_xml(self.L, self.via, terreno.mu, terreno.rodadura, escena,
                                                       (vehicle.front_overhang, vehicle.rear_overhang),
                                                       float(vehicle.width)))
        self.d = mujoco.MjData(self.m)
        a, b = math.radians(terreno.pendiente_deg), math.radians(terreno.dir_deg)
        self.m.opt.gravity[:] = 9.81 * np.array([math.sin(a) * math.cos(b), math.sin(a) * math.sin(b), -math.cos(a)])
        j = lambda n: self.m.joint(n)  # noqa: E731
        self.q_dir = [int(j(n).qposadr[0]) for n in ("dl_dir", "dr_dir")]
        self.v_rueda = [int(j(n).dofadr[0]) for n in ("tl_giro", "tr_giro")]
        self.ref_v = self.ref_d = 0.0

    # ------------------------------------------------------------------ geometria de la direccion
    def _ackermann(self, delta: float) -> tuple[float, float]:
        """Angulo de la rueda izquierda y de la derecha para un angulo de bicicleta delta."""
        t = math.tan(delta)
        return math.atan(self.L * t / (self.L - 0.5 * self.via * t)), math.atan(self.L * t / (self.L + 0.5 * self.via * t))

    def _delta(self) -> float:
        """Angulo de bicicleta equivalente al de las dos ruedas delanteras (media de las cotangentes)."""
        tl, tr = (math.tan(float(self.d.qpos[q])) for q in self.q_dir)
        if abs(tl) < 1e-9 or abs(tr) < 1e-9:
            return 0.5 * (math.atan(tl) + math.atan(tr))
        if tl * tr < 0:
            return 0.0
        return math.atan(2.0 * tl * tr / (tl + tr))

    # ------------------------------------------------------------------ estado
    def reset(self, state: np.ndarray) -> None:
        """Coloca el vehiculo en (x, y, rumbo, v, delta) y lo deja asentado sobre el suelo."""
        mj = self.mj
        x, y, th, v, delta = (float(s) for s in state)
        mj.mj_resetData(self.m, self.d)
        self.d.qpos[:3] = (x, y, RADIO)
        self.d.qpos[3:7] = (math.cos(th / 2), 0.0, 0.0, math.sin(th / 2))
        dl, dr = self._ackermann(delta + self.off)
        self.d.qpos[self.q_dir[0]], self.d.qpos[self.q_dir[1]] = dl, dr
        self.d.qvel[:2] = (v * self.gan * math.cos(th), v * self.gan * math.sin(th))
        for k in self.v_rueda:
            self.d.qvel[k] = v * self.gan / RADIO
        self.ref_v, self.ref_d = v, delta
        self.d.ctrl[:] = (dl, dr, v * self.gan / RADIO, v * self.gan / RADIO)
        mj.mj_forward(self.m, self.d)

    def estado(self) -> np.ndarray:
        q = self.d.qpos
        th = math.atan2(2.0 * (q[3] * q[6] + q[4] * q[5]), 1.0 - 2.0 * (q[5] ** 2 + q[6] ** 2))
        v = RADIO * 0.5 * (float(self.d.qvel[self.v_rueda[0]]) + float(self.d.qvel[self.v_rueda[1]])) / self.gan
        return np.array([float(q[0]), float(q[1]), th, v, self._delta() - self.off])

    def velocidad_real(self) -> float:
        """Velocidad del chasis a lo largo de su eje (lo que avanza de verdad, no lo que marcan las ruedas)."""
        th = self.estado()[2]
        return float(self.d.qvel[0]) * math.cos(th) + float(self.d.qvel[1]) * math.sin(th)

    def mover(self, v_target: float, delta_cmd: float, tau_v: float, tau_delta: float) -> np.ndarray:
        """Un paso del entorno: los lazos de bajo nivel llevan la consigna hacia la orden con sus constantes de
        tiempo y los servos la siguen; el resto lo pone la fisica."""
        mj = self.mj
        av = 1.0 - math.exp(-PASO / max(tau_v, 1e-6))
        ad = 1.0 - math.exp(-PASO / max(tau_delta, 1e-6))
        for _ in range(self.n_sub):
            self.ref_v += (v_target - self.ref_v) * av
            paso_d = (delta_cmd - self.ref_d) * ad
            if self.tope_d > 0:
                paso_d = min(max(paso_d, -self.tope_d), self.tope_d)
            self.ref_d += paso_d
            dl, dr = self._ackermann(self.ref_d + self.off)
            k = math.tan(self._delta()) / self.L  # curvatura actual: cada rueda trasera, a su velocidad
            w = self.ref_v * self.gan / RADIO
            self.d.ctrl[:] = (dl, dr, w * (1.0 - 0.5 * self.via * k), w * (1.0 + 0.5 * self.via * k))
            mj.mj_step(self.m, self.d)
        return self.estado()
