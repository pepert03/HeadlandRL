"""Geometria de la maniobra: poses de inicio/goal, colisiones y factibilidad."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .params import EpisodeParams


def wrap_angle(a: float) -> float:
    """Envuelve un angulo a [-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def tan_fin(crop) -> float:
    """Tangente del angulo del fin de calle (0.0 si las filas acaban todas a la misma altura).

    Con fin de calle oblicuo, la fila cuyo centro esta en x acaba en y = x * tan_fin: las filas acaban
    escalonadas a lo largo de una recta que pasa por la salida, (0, 0)."""
    a = getattr(crop, "end_angle_deg", 0.0)
    return math.tan(math.radians(a)) if a else 0.0


def limite_cabecera(px, crop):
    """Altura (y) del borde exterior de la zona valida, cabecera mas margen, en la abscisa px.

    Lo de siempre: paralelo al fin de calle. Con `borde_angle_deg` (cabecera en cuna, experimento 30) el borde
    gira alrededor de su punto a media maniobra."""
    tb = tan_fin(crop)
    alto = (crop.headland_width + crop.y_margin_top) * math.sqrt(1.0 + tb * tb)
    g = getattr(crop, "borde_angle_deg", None)
    if g is None:
        return px * tb + alto
    xm = 0.5 * crop.n_lanes * crop.row_spacing
    return xm * tb + alto + (px - xm) * math.tan(math.radians(g))


def ocupado(px: np.ndarray, py: np.ndarray, crop) -> np.ndarray:
    """Que puntos estan ocupados, como los veria un sensor (experimento 30): las filas, las paredes laterales y
    el borde exterior de la cabecera. Coincide con `check_footprint_collision` salvo en el fondo del cultivo:
    alli el simulador corta (`crop_depth`), pero no hay nada fisico; las filas siguen."""
    s = crop.row_spacing
    x_goal = crop.n_lanes * s
    fuera = (py > limite_cabecera(px, crop)) | (px < -crop.x_margin) | (px > x_goal + crop.x_margin)
    d_center = np.abs(px - np.round(px / s) * s)
    fila = (np.floor(px / s) + 0.5) * s  # centro de la fila mas cercana a cada punto
    return fuera | ((py < fila * tan_fin(crop)) & (d_center > (s - crop.row_width) / 2.0))


def start_pose(params: EpisodeParams) -> np.ndarray:
    """Pose inicial: salida de la calle origen, mirando a cabecera (+y).

    Calle origen en x=0, linea de cultivo en y=0.
    Retorna [x, y, theta] con theta=pi/2.
    """
    return np.array([0.0, 0.0, math.pi / 2.0], dtype=np.float64)


def goal_pose(params: EpisodeParams) -> np.ndarray:
    """Pose objetivo: entrada de la calle destino, mirando al cultivo (-y). Con fin de calle oblicuo, la
    entrada esta sobre la linea en la que acaban las filas."""
    x_goal = params.crop.n_lanes * params.crop.row_spacing
    return np.array([x_goal, x_goal * tan_fin(params.crop), -math.pi / 2.0], dtype=np.float64)


def pose_errors(
    pose: np.ndarray, goal: np.ndarray
) -> tuple[float, float]:
    """Retorna (distancia euclidea [m], error angular absoluto [rad])."""
    dpos = float(np.hypot(pose[0] - goal[0], pose[1] - goal[1]))
    dtheta = abs(wrap_angle(float(pose[2]) - float(goal[2])))
    return dpos, dtheta


def nearest_alley_distance(x: float, row_spacing: float) -> float:
    """Distancia lateral al centro de la calle (alley) mas cercana."""
    k = round(x / row_spacing)
    return abs(x - k * row_spacing)


def in_crop_zone(y: float) -> bool:
    return y < 0.0


def check_collision(x: float, y: float, params: EpisodeParams) -> tuple[bool, str]:
    """Comprueba colision / salida de zona valida.

    Modelo v0 (simple y documentado):
    - Zona de cabecera 0 <= y <= H: libre, salvo limites exteriores
      x en [-x_margin, x_goal + x_margin], y <= H + y_margin_top.
    - Zona de cultivo y en [-crop_depth, 0): solo es libre el pasillo
      alrededor del centro de cada calle. Fuera del pasillo => colision
      con la fila de vinas.
    - Fuera de esos rangos => salida de zona valida ("out_of_bounds").

    Retorna (colision: bool, motivo: str).
    """
    crop = params.crop
    x_goal = crop.n_lanes * crop.row_spacing

    # Limite exterior general
    if y > crop.headland_width + crop.y_margin_top:
        return True, "out_of_bounds_top"
    if y < -crop.crop_depth:
        return True, "out_of_bounds_bottom"
    if x < -crop.x_margin or x > x_goal + crop.x_margin:
        return True, "out_of_bounds_side"

    # Cabecera: todo libre dentro de los limites
    if y >= 0.0:
        return False, ""

    # Cultivo: solo pasillos
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    if nearest_alley_distance(x, crop.row_spacing) > free_half:
        return True, "vine_row"
    return False, ""


@lru_cache(maxsize=256)
def _footprint_local(
    L: float, front_overhang: float, rear_overhang: float, width: float, ds: float
) -> np.ndarray:
    """Perimetro de la huella en ejes del vehiculo (cacheado por geometria)."""
    xr, xf = -rear_overhang, L + front_overhang
    hw = width / 2.0
    corners = np.array([[xr, -hw], [xf, -hw], [xf, hw], [xr, hw], [xr, -hw]])
    pts = []
    for a, b in zip(corners[:-1], corners[1:]):
        n = max(int(math.ceil(np.hypot(*(b - a)) / ds)), 1)
        t = np.arange(n)[:, None] / n
        pts.append(a + t * (b - a))
    local = np.vstack(pts)
    local.flags.writeable = False
    return local


def footprint_points(
    x: float, y: float, th: float, params: EpisodeParams, ds: float = 0.05
) -> np.ndarray:
    """Puntos del perimetro de la huella del vehiculo (N, 2).

    (x, y, th) es la pose del eje trasero. Basta muestrear el perimetro:
    las filas de vinas son franjas que llegan hasta y=0 desde el fondo del
    cultivo, asi que si cortan el rectangulo cortan tambien su borde.
    `ds` debe ser menor que row_width para no saltarse una fila.
    """
    veh = params.vehicle
    local = _footprint_local(veh.L, veh.front_overhang, veh.rear_overhang, veh.width, ds)
    c, s = math.cos(th), math.sin(th)
    return np.column_stack([
        x + c * local[:, 0] - s * local[:, 1],
        y + s * local[:, 0] + c * local[:, 1],
    ])


def check_footprint_collision(
    x: float, y: float, th: float, params: EpisodeParams, pts: np.ndarray | None = None
) -> tuple[bool, str]:
    """Como `check_collision`, pero para toda la huella del vehiculo.

    `pts` permite reutilizar los puntos de `footprint_points` ya calculados.
    """
    if pts is None:
        pts = footprint_points(x, y, th, params)
    crop = params.crop
    x_goal = crop.n_lanes * crop.row_spacing
    px, py = pts[:, 0], pts[:, 1]
    tb = tan_fin(crop)
    cuna = getattr(crop, "borde_angle_deg", None) is not None
    if tb or cuna:
        # Fin de calle oblicuo. `rel` es la altura de cada punto sobre la linea de fin de calle; el borde
        # exterior de la cabecera es paralelo a ella, a `headland_width` medido en perpendicular (salvo en la
        # cabecera en cuna, `limite_cabecera`). Cada fila acaba a la altura de esa linea en su propio centro
        # (filas escalonadas).
        rel = py - px * tb
        if cuna:
            arriba = py > limite_cabecera(px, crop)
        else:  # la cuenta de siempre, tal cual (los examenes ya pasados no cambian ni en el ultimo decimal)
            arriba = rel > (crop.headland_width + crop.y_margin_top) * math.sqrt(1.0 + tb * tb)
        if arriba.any():
            return True, "out_of_bounds_top"
        if (rel < -crop.crop_depth).any():
            return True, "out_of_bounds_bottom"
        if ((px < -crop.x_margin) | (px > x_goal + crop.x_margin)).any():
            return True, "out_of_bounds_side"
        s = crop.row_spacing
        d_center = np.abs(px - np.round(px / s) * s)
        fila = (np.floor(px / s) + 0.5) * s  # centro de la fila mas cercana a cada punto
        if ((py < fila * tb) & (d_center > (s - crop.row_width) / 2.0)).any():
            return True, "vine_row"
        return False, ""
    if (py > crop.headland_width + crop.y_margin_top).any():
        return True, "out_of_bounds_top"
    if (py < -crop.crop_depth).any():
        return True, "out_of_bounds_bottom"
    if ((px < -crop.x_margin) | (px > x_goal + crop.x_margin)).any():
        return True, "out_of_bounds_side"
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    d_center = np.abs(px - np.round(px / crop.row_spacing) * crop.row_spacing)
    if ((py < 0.0) & (d_center > free_half)).any():
        return True, "vine_row"
    return False, ""


def footprint_min_row_distance(
    x: float, y: float, th: float, params: EpisodeParams, pts: np.ndarray | None = None
) -> float:
    """Holgura lateral minima de la huella a las filas (inf si no esta en cultivo)."""
    if pts is None:
        pts = footprint_points(x, y, th, params)
    crop = params.crop
    tb = tan_fin(crop)
    if tb:  # fin de calle oblicuo: junto a una fila = por debajo de donde acaba esa fila
        in_crop = pts[:, 1] < (np.floor(pts[:, 0] / crop.row_spacing) + 0.5) * crop.row_spacing * tb
    else:
        in_crop = pts[:, 1] < 0.0
    if not in_crop.any():
        return math.inf
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    px = pts[in_crop, 0]
    d_center = np.abs(px - np.round(px / crop.row_spacing) * crop.row_spacing)
    return float(max(0.0, (free_half - d_center).min()))


def min_distance_to_rows(x: float, params: EpisodeParams) -> float:
    """Distancia lateral al borde de fila de vinas mas cercano (>=0).

    Solo tiene sentido en zona de cultivo; en cabecera retorna inf.
    Util para la metrica 'distancia minima a filas'.
    """
    crop = params.crop
    free_half = (crop.row_spacing - crop.row_width) / 2.0
    d_center = nearest_alley_distance(x, crop.row_spacing)
    return max(0.0, free_half - d_center)


def feasibility_margin(params: EpisodeParams) -> float:
    """Margen de factibilidad geometrica (adimensional, v0).

    Compara la anchura de cabecera con el diametro minimo de giro
    necesario para un desplazamiento lateral de `n_lanes * spacing`.
    Regla simple: hacen falta ~2*R_min para un giro en U cerrada de
    una calle; para n calles, el requisito lateral es n*spacing.

    margen = H / (2 * R_min + n_lanes * spacing * 0.0) ... version simple:
    margen = H / (2*R_min). < 1 sugiere maniobra al limite/imposible
    en un solo arco (requeriria marcha atras o mas espacio).

    Es solo un indicador para el regimen 'frontera de factibilidad';
    la deteccion rigurosa de factibilidad (Dubins) llegara con el
    baseline clasico (fase 6).
    """
    r_min = params.vehicle.r_min
    if r_min <= 0:
        return 0.0
    return params.crop.headland_width / (2.0 * r_min)


def is_likely_infeasible(params: EpisodeParams) -> bool:
    """Heuristico v0: cabecera estrecha + radio grande + salto largo."""
    r_min = params.vehicle.r_min
    lateral = params.crop.n_lanes * params.crop.row_spacing
    # Si el diametro minimo supera claramente el espacio + desplazamiento
    return params.crop.headland_width < (r_min * 1.2) and lateral > r_min
