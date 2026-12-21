"""Experiment 30: local occupancy map and wedge-shaped headland (no networks: runs anywhere)."""
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from headland_rl.envs.geometry import check_footprint_collision, headland_limit, is_occupied  # noqa: E402
from headland_rl.envs.local_map import CELL_SIZE, GRID_SIZE, occupancy_map  # noqa: E402
from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams  # noqa: E402

CROP = CropParams(row_spacing=2.4, headland_width=6.0, n_lanes=3)


def test_occupancy_matches_collision_except_crop_bottom():
    rng = np.random.default_rng(0)
    for angle, edge in ((0.0, None), (25.0, None), (-30.0, None), (0.0, 12.0), (20.0, 8.0), (-15.0, -30.0)):
        c = replace(CROP, end_angle_deg=angle, edge_angle_deg=edge)
        p = EpisodeParams(vehicle=VehicleParams(), crop=c)
        pts = np.column_stack([rng.uniform(-6, 14, 1500), rng.uniform(-9, 14, 1500)])
        r = [check_footprint_collision(0.0, 0.0, 0.0, p, q[None]) for q in pts]
        collides = np.array([x[0] for x in r])
        bottom = np.array([x[1] == "out_of_bounds_bottom" for x in r])
        assert bottom.any() and (is_occupied(pts[:, 0], pts[:, 1], c) == collides)[~bottom].all()


def test_wedge_rotates_edge_about_mid_manoeuvre():
    xm = 0.5 * CROP.n_lanes * CROP.row_spacing
    straight = headland_limit(xm, CROP)
    assert straight == CROP.headland_width + CROP.y_margin_top == headland_limit(-3.0, CROP)
    wedge = replace(CROP, edge_angle_deg=10.0)
    assert math.isclose(headland_limit(xm, wedge), straight)  # at mid-manoeuvre the width is the same
    assert headland_limit(0.0, wedge) < straight < headland_limit(2 * xm, wedge)
    # without a wedge, nothing changes: the edge stays parallel to the row end, also when oblique
    obl = replace(CROP, end_angle_deg=20.0)
    assert math.isclose(headland_limit(0.0, obl), headland_limit(0.0, replace(obl, edge_angle_deg=20.0)))
    p = EpisodeParams(vehicle=VehicleParams(), crop=wedge)
    y = 0.5 * (headland_limit(0.0, wedge) + straight)  # free in the straight vineyard, outside on the narrow side of the wedge
    assert check_footprint_collision(0, 0, 0, p, np.array([[0.0, y]])) == (True, "out_of_bounds_top")
    assert not check_footprint_collision(0, 0, 0, replace(p, crop=CROP), np.array([[0.0, y]]))[0]


def test_map_seen_from_vehicle():
    g = occupancy_map(0.0, 0.0, math.pi / 2, CROP)  # at the lane exit, facing the headland
    assert g.shape == (GRID_SIZE, GRID_SIZE) and g.dtype == np.uint8
    m = GRID_SIZE // 2
    assert g[m:m + 8, m - 1:m + 1].max() == 0  # ahead, free headland
    assert g[-1].min() == 255  # at the far end, beyond the outer edge (7 m away)
    # the side walls are 2 m away: on the left (high columns) it is close; on the right, beyond the lanes
    assert g[m + 2, m + int(2.5 / CELL_SIZE):].min() == 255 and g[m + 2, :m].max() == 0
    # behind, the rows: 1.2 m either side of the lane centre, 0.5 m thick
    row = g[m - 6, :]
    assert row[m - 1] == 0 and row[m] == 0 and row[m + 2] > 100 and row[m - 3] > 100
    # each cell's occupied fraction is fractional: a 0.5 m row does not always fill a whole cell
    assert 0 < int(np.unique(g).size) - 2
    # rotating the vehicle rotates the map: facing the crop, what is ahead is what was previously behind
    v = occupancy_map(0.0, 0.0, -math.pi / 2, CROP)
    assert (v == g[::-1, ::-1]).all()
    # the map distinguishes what the 3 numbers do not capture: closer walls or a wedge-shaped headland
    assert (occupancy_map(0.0, 2.0, 0.3, replace(CROP, x_margin=1.0)) != occupancy_map(0.0, 2.0, 0.3, CROP)).any()
    assert (occupancy_map(0.0, 2.0, 0.3, replace(CROP, edge_angle_deg=12.0)) != occupancy_map(0.0, 2.0, 0.3, CROP)).any()


def test_derive_eval_set_draws_angle_and_wedge(tmp_path):
    import json
    import subprocess

    root = Path(__file__).resolve().parents[1]
    base = {"meta": {"version": "t"}, "scenarios": [
        {"id": i, "feasible": True, "start": [0.0, 0.0, math.pi / 2],
         "params": {"vehicle": VehicleParams().__dict__, "crop": {**CROP.__dict__, "headland_width": 8.0}}}
        for i in range(12)]}
    (tmp_path / "base.json").write_text(json.dumps(base), encoding="utf-8")
    for opts, field in ((["--end-angle-max", "35"], "end_angle_deg"), (["--edge-angle-max", "15"], "edge_angle_deg")):
        out = tmp_path / f"{field}.json"
        subprocess.run([sys.executable, str(root / "scripts/derive_exam.py"), "--base", str(tmp_path / "base.json"),
                        "--seed", "1", "--out", str(out), *opts], check=True, cwd=root)
        v = np.array([s["params"]["crop"][field] for s in json.loads(out.read_text(encoding="utf-8"))["scenarios"]])
        assert len(v) == 12 and len(set(v)) == 12 and (v > 0).any() and (v < 0).any()
        if field == "edge_angle_deg":
            assert ((np.abs(v) >= 7.5) & (np.abs(v) <= 15.0)).all()
        else:
            assert (np.abs(v) <= 35.0).all()
