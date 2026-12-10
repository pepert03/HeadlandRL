"""Experimento 30: mapa local de ocupacion y cabecera en cuna (sin redes: se puede pasar en cualquier sitio)."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from headland_rl.envs.geometry import check_footprint_collision, limite_cabecera, ocupado  # noqa: E402
from headland_rl.envs.mapa import CELDA, LADO, mapa_local  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

CROP = CropParams(row_spacing=2.4, headland_width=6.0, n_lanes=3)


def test_ocupado_es_lo_que_choca_salvo_el_fondo_del_cultivo():
    rng = np.random.default_rng(0)
    for ang, borde in ((0.0, None), (25.0, None), (-30.0, None), (0.0, 12.0), (20.0, 8.0), (-15.0, -30.0)):
        c = replace(CROP, end_angle_deg=ang, borde_angle_deg=borde)
        p = EpisodeParams(vehicle=VehicleParams(), crop=c)
        pts = np.column_stack([rng.uniform(-6, 14, 1500), rng.uniform(-9, 14, 1500)])
        r = [check_footprint_collision(0.0, 0.0, 0.0, p, q[None]) for q in pts]
        choca = np.array([x[0] for x in r])
        fondo = np.array([x[1] == "out_of_bounds_bottom" for x in r])
        assert fondo.any() and (ocupado(pts[:, 0], pts[:, 1], c) == choca)[~fondo].all()


def test_la_cuna_gira_el_borde_alrededor_de_media_maniobra():
    xm = 0.5 * CROP.n_lanes * CROP.row_spacing
    recto = limite_cabecera(xm, CROP)
    assert recto == CROP.headland_width + CROP.y_margin_top == limite_cabecera(-3.0, CROP)
    cuna = replace(CROP, borde_angle_deg=10.0)
    assert math.isclose(limite_cabecera(xm, cuna), recto)  # a media maniobra mide lo mismo
    assert limite_cabecera(0.0, cuna) < recto < limite_cabecera(2 * xm, cuna)
    # sin cuna, nada cambia: el borde sigue paralelo al fin de calle, tambien si es oblicuo
    obl = replace(CROP, end_angle_deg=20.0)
    assert math.isclose(limite_cabecera(0.0, obl), limite_cabecera(0.0, replace(obl, borde_angle_deg=20.0)))
    p = EpisodeParams(vehicle=VehicleParams(), crop=cuna)
    y = 0.5 * (limite_cabecera(0.0, cuna) + recto)  # libre en el viñedo recto, fuera en el lado estrecho de la cuna
    assert check_footprint_collision(0, 0, 0, p, np.array([[0.0, y]])) == (True, "out_of_bounds_top")
    assert not check_footprint_collision(0, 0, 0, replace(p, crop=CROP), np.array([[0.0, y]]))[0]


def test_mapa_visto_desde_el_vehiculo():
    g = mapa_local(0.0, 0.0, math.pi / 2, CROP)  # a la salida de la calle, mirando a la cabecera
    assert g.shape == (LADO, LADO) and g.dtype == np.uint8
    m = LADO // 2
    assert g[m:m + 8, m - 1:m + 1].max() == 0  # delante, cabecera libre
    assert g[-1].min() == 255  # al fondo, mas alla del borde exterior (a 7 m)
    # las paredes laterales estan a 2 m: a la izquierda (columnas altas) queda cerca; a la derecha, tras las calles
    assert g[m + 2, m + int(2.5 / CELDA):].min() == 255 and g[m + 2, :m].max() == 0
    # detras, las filas: a 1,2 m a cada lado del centro de la calle, con 0,5 m de grosor
    fila = g[m - 6, :]
    assert fila[m - 1] == 0 and fila[m] == 0 and fila[m + 2] > 100 and fila[m - 3] > 100
    # la parte ocupada de cada celda se mide con decimales: una fila de 0,5 m no llena una celda entera siempre
    assert 0 < int(np.unique(g).size) - 2
    # girar el vehiculo gira el mapa: mirando hacia el cultivo, lo de delante es lo que antes estaba detras
    v = mapa_local(0.0, 0.0, -math.pi / 2, CROP)
    assert (v == g[::-1, ::-1]).all()
    # el mapa distingue lo que los 3 numeros no dicen: paredes mas cerca o cabecera en cuna
    assert (mapa_local(0.0, 2.0, 0.3, replace(CROP, x_margin=1.0)) != mapa_local(0.0, 2.0, 0.3, CROP)).any()
    assert (mapa_local(0.0, 2.0, 0.3, replace(CROP, borde_angle_deg=12.0)) != mapa_local(0.0, 2.0, 0.3, CROP)).any()


def test_derivar_examen_sortea_angulo_y_cuna(tmp_path):
    import json
    import subprocess

    raiz = Path(__file__).resolve().parents[1]
    base = {"meta": {"version": "t"}, "scenarios": [
        {"id": i, "feasible": True, "start": [0.0, 0.0, math.pi / 2],
         "params": {"vehicle": VehicleParams().__dict__, "crop": {**CROP.__dict__, "headland_width": 8.0}}}
        for i in range(12)]}
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    for opc, campo in ((["--angulo-max", "35"], "end_angle_deg"), (["--borde-max", "15"], "borde_angle_deg")):
        out = tmp_path / f"{campo}.json"
        subprocess.run([sys.executable, str(raiz / "scripts/derivar_examen.py"), "--base", str(tmp_path / "base.json"),
                        "--seed", "1", "--out", str(out), *opc], check=True, cwd=raiz)
        v = np.array([s["params"]["crop"][campo] for s in json.loads(out.read_text(encoding="utf-8"))["scenarios"]])
        assert len(v) == 12 and len(set(v)) == 12 and (v > 0).any() and (v < 0).any()
        if campo == "borde_angle_deg":
            assert ((np.abs(v) >= 7.5) & (np.abs(v) <= 15.0)).all()
        else:
            assert (np.abs(v) <= 35.0).all()
