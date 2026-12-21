"""Animations (GIF) drawn like the article figures: each frame is a TikZ figure.

2D: the top view of paper_figures_topview.py (plot, rows, tractor, blue trajectory; dashed when reversing).
3D: the perspective of Fig. 6 (paper_figures_tikz.py imagined_figure).

All frames of an animation go into a single document (one page per frame) with the same bounding box, are
converted to PNG with pdftoppm and assembled into a GIF (docs/media).

  uv run python scripts/paper_videos.py record            (episodes not saved before -> runs/paper_figures/videos.pkl)
  uv run python scripts/paper_videos.py step_A_scene step_A_scene_3d gallery_B gallery_C rollout_gallery rollout_improvements
"""
from __future__ import annotations

import math
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np
from PIL import Image

import paper_figures_topview as P
import paper_figures_tikz as F
from paper_figures_tikz import Camera, path_, footprint, solid, shadow, vehicle3d

DATA_DIR = ROOT / "runs/paper_figures"
TMP = DATA_DIR / "video_tmp"
MEDIA = ROOT / "docs/media"
DT = 0.1  # s per simulator step


# ------------------------------------------------------------------ from pages to GIF
def gif(name: str, pages: list[str], dpi: int, dur_s: float, final: float = 2.0, out: Path | None = None) -> Path:
    """pages: each tikzpicture (already with its fixed bounding box). dur: seconds per frame."""
    TMP.mkdir(parents=True, exist_ok=True)
    tex = TMP / f"{name}.tex"
    tex.write_text(F.LATEX_PREAMBLE + "\n".join(pages) + "\n\\end{document}\n", encoding="utf-8", newline="\n")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name], cwd=TMP,
                       capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise RuntimeError(r.stdout[-2500:])
    for p in TMP.glob(f"{name}-*.png"):
        p.unlink()
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", f"{name}.pdf", name], cwd=TMP, check=True)
    fot = sorted(TMP.glob(f"{name}-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    im = [Image.open(p).convert("RGB") for p in fot]
    w, h = im[0].size
    im = [x if x.size == (w, h) else x.resize((w, h)) for x in im]
    # a single palette for all frames, built from a few spread-out ones
    sample = Image.new("RGB", (w, h * 4))
    for i, k in enumerate(np.linspace(0, len(im) - 1, 4).astype(int)):
        sample.paste(im[k], (0, i * h))
    palette = sample.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    q = [x.quantize(palette=palette, dither=Image.Dither.NONE) for x in im]
    out = out or MEDIA / f"{name}.gif"
    d = [int(round(dur_s * 1000))] * len(q)
    d[-1] = int(final * 1000)
    q[0].save(out, save_all=True, append_images=q[1:], duration=d, loop=0, optimize=True, disposal=1)
    im[-1].save(out.with_suffix(".png"))
    for p in fot:
        p.unlink()
    for e in ("aux", "log"):
        (TMP / f"{name}.{e}").unlink(missing_ok=True)
    print(f"-> {out.relative_to(ROOT)}: {len(q)} frames, {w}x{h}, {out.stat().st_size / 1e6:.1f} MB", flush=True)
    return out


def frame_indices(n: int, every: int) -> list[int]:
    k = list(range(0, n, every))
    return k if k[-1] == n - 1 else k + [n - 1]


def bounding_box(x0, y0, x1, y1) -> str:
    return f"\\path[use as bounding box] ({x0:.3f},{y0:.3f}) rectangle ({x1:.3f},{y1:.3f});"


def draw_clock(T, x, y, t, anchor="north") -> None:
    T.append(f"\\node[anchor={anchor},font=\\footnotesize,inner sep=2pt] at ({x:.3f},{y:.3f}) {{$t={t:4.1f}$\\,s}};")


# ------------------------------------------------------------------ 2D
def driven_path(T, S, k, col="az", w=1.15) -> None:
    """What has been driven up to step k: solid forward, dashed in reverse."""
    if k < 1:
        return
    for at, q in P.parts(S[:k + 1]):
        P.draw_path(T, q, col, w, at)


def alley_goal(p) -> tuple:
    c, v = p.crop, p.vehicle
    return (c.n_lanes * c.row_spacing, -.4 - v.L / 2, -math.pi / 2)


def panel2d(T, p, S, k, y0, y1, window, f, w, goal=None) -> None:
    P.draw_plot(T, p.crop, y0, y1, f, window=window)
    if goal is not None:
        P.meta(T, goal, P.veh(p.vehicle), f)
    driven_path(T, S, k, "az", w)
    T.append(P.tractor(S[k, :3], S[k, 4], P.veh(p.vehicle), f))


def full_sequence(r) -> np.ndarray:
    return np.vstack([r["before"], r["S"], r["after"]])


def single_panel_2d(name, p, S, goal, every=2, dur_s=.1, scale=.62, dpi=220, label_text=None) -> None:
    """A single panel: the whole turn seen from above."""
    c = p.crop
    xg = c.n_lanes * c.row_spacing
    y0 = min(-5.0, S[:, 1].min() - p.vehicle.L - p.vehicle.front_overhang - .5)
    y1 = c.headland_width + c.y_margin_top
    m = max(3.6, xg / 2 + 1.6)
    window = (xg / 2 - m, xg / 2 + m)
    panel_w, panel_h = (window[1] - window[0]) * scale, (y1 - y0) * scale
    foot_h = .55 + (.4 if label_text else 0)
    pag = []
    for k in frame_indices(len(S), every):
        T = P.begin(1)
        T.append(bounding_box(0, -foot_h, panel_w, panel_h))
        T.append(f"\\begin{{scope}}[shift={{({-window[0] * scale:.3f},{-y0 * scale:.3f})}},x={scale}cm,y={scale}cm]")
        panel2d(T, p, S, k, y0, y1, window, .9, 1.2, goal)
        T.append("\\end{scope}")
        draw_clock(T, panel_w / 2, 0, k * DT)
        if label_text and k == len(S) - 1:
            T.append(f"\\node[anchor=north,font=\\footnotesize,text={label_text[1]},inner sep=2pt] at ({panel_w / 2:.3f},-.45) {{{label_text[0]}}};")
        T.append("\\end{tikzpicture}")
        pag.append("\n".join(T))
    gif(name, pag, dpi=dpi, dur_s=dur_s)


def step_A_scene() -> None:
    """The three-segment turn of policy A (step A), as in the step A figure."""
    r = pickle.load(open(DATA_DIR / "topview.pkl", "rb"))["A"][0]
    single_panel_2d("step_A_scene", r["params"], full_sequence(r), alley_goal(r["params"]))


# ------------------------------------------------------------------ 3D
CAM3 = Camera(-101, 43)


def scene_3d(T, crop, v, S, k, x0, x1, y0, y1, goal=None) -> None:
    """Ground with grid, rows, goal, the driven path and the tractor at step k, ordered from far to near."""
    cam, s = CAM3, crop.row_spacing
    ground = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    T.append(f"\\fill[black!4] {path_(cam(ground))}--cycle;")
    for x in np.arange(math.ceil(x0), x1 + .01, 1.0):
        T.append(f"\\draw[black!16,line width=.2pt] {path_(cam([(x, y0), (x, y1)]))};")
    for y in np.arange(math.ceil(y0), y1 + .01, 1.0):
        T.append(f"\\draw[black!16,line width=.2pt] {path_(cam([(x0, y), (x1, y)]))};")
    T.append(f"\\draw[black!60,line width=.4pt] {path_(cam([(x0, y0), (x0, y1), (x1, y1), (x1, y0)]))};")
    insert_at = len(T)
    if goal is not None:
        T.append(f"\\filldraw[fill=white,draw=black,line width=.45pt,densely dashed] {path_(cam(footprint(goal, v)))}--cycle;")
    if k >= 1:
        for at, q in P.parts(S[:k + 1]):
            pat = "dash pattern=on 2.4pt off 1.5pt" if at else "line cap=round"
            T.append(f"\\draw[az,line width=1.2pt,line join=round,{pat}] {path_(cam(q))};")
    e = S[k]
    co, si = math.cos(e[2]), math.sin(e[2])
    ex = e[0] + .5 * v[0] * co
    outside = e[1] + min(0, v[0] * si) - .6 > 0
    box = [(e[0] + co * a - si * b, e[1] + si * a + co * b, z) for a, b, z in
            [(p, q, z) for p in (-.3, v[0] + v[2]) for q in (-.6, .6) for z in (0, .8)] + [(p, q, 1.6) for p in (-.2, .65) for q in (-.35, .35)]]
    rows, shadows = [], [shadow(cam, box)]
    for i in range(math.floor(x0 / s) - 1, math.ceil(x1 / s) + 1):
        a, b = (i + .5) * s - crop.row_width / 2, (i + .5) * s + crop.row_width / 2
        if a < x0 or b > x1:
            continue
        vv = [(x, y, z) for z in (0, .85) for x, y in ((a, y0), (b, y0), (b, 0), (a, 0))]
        ff = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        rows.append((a, solid(cam, vv, ff, (.80, .87, .78))))
        shadows.append(shadow(cam, vv))
    T[insert_at:insert_at] = shadows
    tr = vehicle3d(cam, e[:3], float(e[4]), v)
    # the camera looks from the left: rows to the right of the tractor go behind it; those to the left, in front
    T += [q for a, q in sorted(rows, reverse=True) if not outside and a > ex] + [tr]
    T += [q for a, q in sorted(rows, reverse=True) if outside or a <= ex]


def single_panel_3d(name, p, S, goal, every=2, dur_s=.1, scale=.62, dpi=220) -> None:
    c, vv = p.crop, p.vehicle
    v = (vv.L, vv.width, vv.front_overhang, vv.rear_overhang)
    xg = c.n_lanes * c.row_spacing
    m = max(3.4, xg / 2 + 1.6)
    x0, x1 = xg / 2 - m, xg / 2 + m
    y0, y1 = min(-5.0, S[:, 1].min() - vv.L - vv.front_overhang - .5), c.headland_width + c.y_margin_top
    esq = CAM3([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (0, 2.0)]) * scale
    bx0, by0 = esq.min(0)
    bx1, by1 = esq.max(0)
    pag = []
    for k in frame_indices(len(S), every):
        T = P.begin(1)
        T.append(bounding_box(bx0, by0 - .55, bx1, by1))
        T.append(f"\\begin{{scope}}[x={scale}cm,y={scale}cm]")
        scene_3d(T, c, v, S, k, x0, x1, y0, y1, goal)
        T.append("\\end{scope}")
        draw_clock(T, (bx0 + bx1) / 2, by0, k * DT)
        T.append("\\end{tikzpicture}")
        pag.append("\n".join(T))
    gif(name, pag, dpi=dpi, dur_s=dur_s)


def step_A_scene_3d() -> None:
    r = pickle.load(open(DATA_DIR / "topview.pkl", "rb"))["A"][0]
    single_panel_3d("step_A_scene_3d", r["params"], full_sequence(r), alley_goal(r["params"]))


# ------------------------------------------------------------------ synchronised 2D grids
def draw_modes(T, S, mode, k, w) -> None:
    """The path up to k coloured by what the vehicle is doing (as in the rollout improvements figure)."""
    mode = np.asarray(mode)
    j = 1
    while j <= k:
        e = j
        while e <= k and mode[e] == mode[j]:
            e += 1
        q = S[j - 1:e, :2]
        if len(q) > 1 and np.linalg.norm(np.diff(q, axis=0), axis=1).sum() > .01:
            P.draw_path(T, P.thin_points(q, .05), P.MODES[mode[j]], w, False, False)
        j = e


def animated_grid(name, R, captions, width, cols, row_heights, f, w, every, dur_s, dpi, header=None, legend=None, end_captions=None) -> None:
    """R: panels {params, S, mode?, goal?}; all advance together and each stays still when it finishes.
    end_captions: text (and colour) shown below each panel when it finishes."""
    row_list = [list(range(i, min(i + cols, len(R)))) for i in range(0, len(R), cols)]
    gap = .3
    panel_w = (width - gap * (cols - 1)) / cols
    n_lines = max(t.count("\\\\") + 1 for t in captions) if captions else 0
    foot_h = .36 * n_lines + .2 + (.32 if end_captions else 0)
    geo, yb = [], -(.55 if header else 0)
    for row, h in zip(row_list, row_heights):
        y0 = min(R[i]["S"][:, 1].min() - R[i]["params"].vehicle.L - R[i]["params"].vehicle.front_overhang for i in row) - .4
        scale = min(min(panel_w / (R[i]["params"].crop.n_lanes * R[i]["params"].crop.row_spacing + 3.2),
                      h / (R[i]["S"][:, 1].max() + R[i]["params"].vehicle.L + 1.0 - y0)) for i in row)
        for c, i in enumerate(row):
            cr = R[i]["params"].crop
            xc = cr.n_lanes * cr.row_spacing / 2
            geo.append((i, c * (panel_w + gap), yb, scale, y0, (xc - panel_w / scale / 2, xc + panel_w / scale / 2), h))
        yb -= h + foot_h
    two_rows = bool(legend) and width < 13  # legend in two rows if it does not fit next to the clock
    bottom = yb - (.8 if two_rows else .45 if legend else .35 if end_captions else 0)
    n = max(len(r["S"]) for r in R)
    pag = []
    for k in frame_indices(n, every):
        T = P.begin(1)
        T.append(bounding_box(0, bottom, width, .05))
        if header:
            T.append(header)
        for i, x, ybb, scale, y0, window, h in geo:
            r = R[i]
            S, kk = r["S"], min(k, len(r["S"]) - 1)
            p = r["params"]
            T.append(f"\\begin{{scope}}[shift={{({x - window[0] * scale:.3f},{ybb - h - y0 * scale:.3f})}},x={scale:.4f}cm,y={scale:.4f}cm]")
            P.draw_plot(T, p.crop, y0, y0 + h / scale, f, window=window)
            if r.get("goal") is not None:
                P.meta(T, r["goal"], P.veh(p.vehicle), f)
            if r.get("mode") is not None:
                draw_modes(T, S, r["mode"], kk, w)
            else:
                driven_path(T, S, kk, "az", w)
            T.append(P.tractor(S[kk, :3], S[kk, 4], P.veh(p.vehicle), f))
            T.append("\\end{scope}")
            if captions and captions[i]:
                T.append(f"\\node[anchor=north,align=center,font=\\scriptsize,inner sep=2pt] at ({x + panel_w / 2:.3f},{ybb - h:.3f}) {{{captions[i]}}};")
            if end_captions and kk == len(S) - 1:
                tx, col = end_captions[i]
                T.append(f"\\node[anchor=north,font=\\scriptsize,text={col},inner sep=2pt] at ({x + panel_w / 2:.3f},{ybb - h - .36 * n_lines - .05:.3f}) {{{tx}}};")
        if legend:
            T.append(legend(bottom + .2, two_rows))
        ty, an_t = (bottom + .4, "east") if two_rows else (bottom + (.4 if legend else .25), "north east")
        T.append(f"\\node[anchor={an_t},font=\\footnotesize,inner sep=1pt] at ({width:.3f},{ty:.3f}) {{$t={k * DT:4.1f}$\\,s}};")
        T.append("\\end{tikzpicture}")
        pag.append("\n".join(T))
    gif(name, pag, dpi=dpi, dur_s=dur_s)


def with_goal(r) -> dict:
    return {"params": r["params"], "S": full_sequence(r), "goal": alley_goal(r["params"])}


def gallery_B() -> None:
    D = pickle.load(open(DATA_DIR / "topview.pkl", "rb"))
    R = [D["B"][i] for i in (0, 3, 4, 1, 5, 2)]
    tx = [f"$H={r['params'].crop.headland_width:.1f}$\\,m, $d={r['params'].crop.n_lanes}\\times{r['params'].crop.row_spacing:.2f}$\\,m\\\\[-1pt]{P.segments(r)}" for r in R]
    animated_grid("gallery_B", [with_goal(r) for r in R], tx, 10.7, 3, (3.9, 2.6), .6, .95, 3, .1, 180)


def gallery_C() -> None:
    D = pickle.load(open(DATA_DIR / "topview.pkl", "rb"))
    R = D["C"]
    tx = [f"$L={r['params'].vehicle.L:.2f}$\\,m, $\\delta_{{\\max}}={r['params'].vehicle.delta_max_deg:.0f}^\\circ$\\\\[-1pt]"
          f"$\\tau_v={r['params'].vehicle.tau_v:.2f}$\\,s, $\\tau_\\delta={r['params'].vehicle.tau_delta:.2f}$\\,s\\\\[-1pt]"
          f"$R_{{\\min}}={r['params'].vehicle.r_min:.1f}$\\,m\\\\[-1pt]{P.segments(r)}" for r in R]
    animated_grid("gallery_C", [with_goal(r) for r in R], tx, 10.7, 3, (3.9, 3.9), .6, .95, 3, .1, 180)


def modes_legend(y, two_rows=False) -> str:
    out, X = [], 1.0
    labels = ("own policy", "another policy of the pool", "stopped", "reversing for recovery")
    for i, ((m, col), n, a) in enumerate(zip(P.MODES.items(), labels, (2.6, 4.2, 2.1, 3.6))):
        if two_rows:
            X, yy = (.4, 4.0)[i % 2], y + (.4 if i < 2 else 0)
        else:
            yy = y
        out.append(f"\\draw[{col},line width=1.4pt] ({X:.2f},{yy:.2f})--+(.5,0);\\node[legend_ax,font=\\scriptsize] at ({X + .55:.2f},{yy:.2f}) {{{n}}};")
        X += a
    return "\n".join(out)


REGIMES = {"id": "in distribution", "ood_dynamics": "new vehicle", "ood_geometry": "new vineyard", "ood_joint": "new vineyard and vehicle",
       "feasibility_edge": "feasibility edge"}


def rollout_gallery() -> None:
    g = pickle.load(open(ROOT / "runs/rollout/gallery.pkl", "rb"))
    R = [{"params": r["params"], "S": r["state"], "mode": r["mode"], "goal": r["goal"]} for r in g["recs"]]
    tx = [f"$H={r['params'].crop.headland_width:.1f}$\\,m, $d={r['params'].crop.n_lanes}\\times{r['params'].crop.row_spacing:.2f}$\\,m\\\\[-1pt]"
          f"$L={r['params'].vehicle.L:.2f}$\\,m, $R_{{\\min}}={r['params'].vehicle.r_min:.1f}$\\,m" for r in g["recs"]]
    ended = [("completed" if r["ok"] else "failed", "ve" if r["ok"] else "ro") for r in g["recs"]]
    animated_grid("rollout_gallery", R, tx, 10.7, 3, (3.3, 3.3, 3.3), .6, .95, 4, .1, 180, legend=modes_legend, end_captions=ended)


def rollout_improvements() -> None:
    d = pickle.load(open(ROOT / "runs/rollout/visualisation.pkl", "rb"))
    tit = ["F\\textsubscript{pert}", "+ simulate 10 policies", "+ 70 policies", "+ identified vehicle", "+ back up and retry"]
    outcome_style = {"success": ("completed", "ve"), "collision": ("collision", "ro"), "timeout": ("time out", "na!80!black")}
    R, ended, tx = [], [], []
    for sid in d["ids"]:
        for e in d["stages"]:
            r = d["rec"][(e, sid)]
            R.append({"params": r["params"], "S": r["state"], "mode": r["mode"], "goal": r["goal"]})
            ended.append(outcome_style[r["res"]])
            tx.append(f"scenario {sid}: {REGIMES[r['regime']]}")
    cel = 15.0 / 5
    header = "\n".join(f"\\node[anchor=south,font=\\scriptsize,inner sep=1pt] at ({(k + .5) * cel - .06:.3f},-.5) {{{t}}};" for k, t in enumerate(tit))
    tx = [t if i % 5 == 2 else "" for i, t in enumerate(tx)]  # the scenario, once per row
    animated_grid("rollout_improvements", R, tx, 15.0, 5, (2.9,) * len(d["ids"]), .5, .85, 4, .075, 130, header=header, legend=modes_legend, end_captions=ended)


# ------------------------------------------------------------------ exams, step A with plots, and bulb turn
DONE = {"SUCCESS": ("completed", "ve"), "COLISION": ("collision with the row", "ro"), "TIMEOUT": ("time out", "na!80!black")}


def outcome_label(info) -> tuple:
    return DONE["SUCCESS"] if info["success"] else DONE["COLISION"] if info["collided"] else DONE["TIMEOUT"]


def exams() -> None:
    d = pickle.load(open(DATA_DIR / "videos.pkl", "rb"))
    for name in ("examen_A_nominal_fallo", "examen_A_id_fallo", "examen_B_id_exito", "examen_B_calle_estrecha_fallo"):
        r = d[name]
        single_panel_2d(name, r["params"], r["state"], r["goal"], label_text=outcome_label(r["info"]))


def step_A() -> None:
    """The step A scene and, on the right, command and response of speed and steering, and the gear."""
    r = pickle.load(open(DATA_DIR / "videos.pkl", "rb"))["step_A"]
    p, S, C, G = r["params"], r["state"], r["cmd"], r["gear"]
    c = p.crop
    xg, scale = c.n_lanes * c.row_spacing, .5
    y0, y1 = -5.0, c.headland_width + c.y_margin_top
    window = (xg / 2 - 3.6, xg / 2 + 3.6)
    panel_w, panel_h = (window[1] - window[0]) * scale, (y1 - y0) * scale
    t = np.arange(len(S)) * DT
    tmax = t[-1]
    ax0, aw, ah, step_y = panel_w + 1.7, 5.8, 1.05, (panel_h - .3) / 3

    def series(tt, yy, k):
        return " ".join(f"({a:.2f},{b:.3f})" for a, b in zip(tt[:k + 1], yy[:k + 1]))

    pag = []
    for k in frame_indices(len(S), 2):
        T = P.begin(1)
        T.append(bounding_box(0, min(-.55, panel_h - .45 - ah - 2 * step_y - 1.3), ax0 + aw + .3, panel_h + .1))
        T.append(f"\\begin{{scope}}[shift={{({-window[0] * scale:.3f},{-y0 * scale:.3f})}},x={scale}cm,y={scale}cm]")
        panel2d(T, p, S, k, y0, y1, window, .8, 1.15, r["goal"])
        T.append("\\end{scope}")
        draw_clock(T, panel_w / 2, 0, k * DT)
        axes_list = [("speed [m/s]", C[:, 0], S[:, 3], (-.7, 1.0)),
                ("steering [deg]", np.degrees(C[:, 1]), np.degrees(S[:, 4]), (-32, 32)),
                ("gear", None, G.astype(float), (-1.4, 1.4))]
        for j, (title, command, real, (lo, hi)) in enumerate(axes_list):
            y = panel_h - .45 - ah - j * step_y
            extra = ",ytick={-1,1},yticklabel style={font=\\scriptsize},yticklabels={reverse,forward}" if command is None else ""
            xl = ",xlabel={$t$ [s]}" if j == 2 else ",xticklabels={}"
            T.append(f"\\begin{{axis}}[at={{({ax0:.2f}cm,{y:.2f}cm)}},anchor=south west,width={aw}cm,height={ah}cm,scale only axis,"
                     f"{P.AXIS_STYLE},xmin=0,xmax={tmax:.1f},ymin={lo},ymax={hi},title={{{title}}},title style={{font=\\footnotesize,yshift=-4pt}}{xl}{extra}]")
            if k >= 1:
                if command is not None:
                    T.append(f"\\addplot[black!45,line width=.6pt,const plot,dash pattern=on 2pt off 1.2pt] coordinates {{{series(t, command, k)}}};")
                    T.append(f"\\addplot[az,line width=1.1pt] coordinates {{{series(t, real, k)}}};")
                else:
                    T.append(f"\\addplot[az,line width=1.1pt,const plot] coordinates {{{series(t, real, k)}}};")
            T.append(f"\\draw[black!60,line width=.4pt] (axis cs:{t[k]:.2f},{lo}) -- (axis cs:{t[k]:.2f},{hi});")
            T.append("\\end{axis}")
        yl = panel_h - .45 - ah - 2 * step_y - 1.05
        T.append(f"\\draw[black!45,line width=.8pt,dash pattern=on 2pt off 1.2pt] ({ax0 + .6:.2f},{yl})--+(.5,0);\\node[legend_ax,font=\\scriptsize] at ({ax0 + 1.15:.2f},{yl}) {{command}};")
        T.append(f"\\draw[az,line width=1.2pt] ({ax0 + 3.0:.2f},{yl})--+(.5,0);\\node[legend_ax,font=\\scriptsize] at ({ax0 + 3.55:.2f},{yl}) {{vehicle}};")
        T.append("\\end{tikzpicture}")
        pag.append("\n".join(T))
    gif("step_A", pag, dpi=150, dur_s=.1)


def bulb_vs_fishtail() -> None:
    d = pickle.load(open(DATA_DIR / "videos.pkl", "rb"))["bulb"]
    R, tx, ended = [], [], []
    for b in d:
        c, v = b["params"].crop, b["params"].vehicle
        info = f"$H={c.headland_width:.1f}$\\,m, $d={c.n_lanes}\\times{c.row_spacing:.2f}$\\,m\\\\[-1pt]$R_{{\\min}}={v.r_min:.1f}$\\,m"
        R.append({"params": b["params"], "S": b["fishtail"], "goal": b["goal"]})
        tx.append(info)
        ended.append((f"completed in {len(b['fishtail']) * DT:.0f}\\,s", "ve"))
        R.append({"params": b["params"], "S": b["bulb"], "goal": b["goal"]})
        tx.append(info)
        ended.append((f"{b['length']:.1f}\\,m: about {len(b['bulb']) * DT:.0f}\\,s at top speed", "black!70"))
    header = ("\\node[anchor=south,font=\\footnotesize,inner sep=1pt] at (1.95,-.5) {Best model: with reverse (dashed)};\n"
           "\\node[anchor=south,font=\\footnotesize,inner sep=1pt] at (6.05,-.5) {Bulb turn planned forward only};")
    animated_grid("bulb_vs_fishtail", R, tx, 8.2, 2, (5.0, 5.0), .6, 1.0, 3, .1, 120, header=header, end_captions=ended)


# ------------------------------------------------------------------ episodes not saved before
def record() -> None:
    """Exams of steps A and B (the same scenarios as the old GIFs), nominal step A with its commands, and
    the best model of exp. 10 vs the bulb turn. Saves runs/paper_figures/videos.pkl."""
    import json

    import torch
    from stable_baselines3 import PPO

    torch.set_num_threads(2)
    sys.path[:0] = [str(ROOT / "experiments/10_rollout")]
    import bulb as B
    import rollout as RO
    import visualize_policy as VP
    from visualise import STUDENT, STAGES

    from headland_rl.config import build_env, load_config
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    by_id = {x["id"]: x for x in json.load(open(ROOT / "data/eval/eval_set_v1.json", encoding="utf-8"))["scenarios"]}

    def scenario(i):
        sc = by_id[i]
        return {"params": EpisodeParams(vehicle=VehicleParams(**sc["params"]["vehicle"]), crop=CropParams(**sc["params"]["crop"])),
                "start": sc["start"]}, sc

    out = {}
    for step, cases in (("A", [("step_A", None), ("examen_A_nominal_fallo", 281), ("examen_A_id_fallo", 0)]),
                        ("B", [("examen_B_id_exito", 4), ("examen_B_calle_estrecha_fallo", 0)])):
        env = build_env(load_config(str(ROOT / f"configs/train_{step}.yaml")))
        m = PPO.load(str(ROOT / f"runs/{step}/seed_0/best_model.zip"))
        pol = lambda o, m=m: m.predict(o, deterministic=True)[0]  # noqa: E731
        for name, i in cases:
            rec = VP.rollout(env, pol, 0, None) if i is None else VP.rollout(env, pol, i, scenario(i)[0])
            out[name] = rec
            print(name, VP.outcome_text(rec["info"]), f"{len(rec['state']) * DT:.1f} s", flush=True)
    env = build_env(load_config(str(ROOT / "configs/train_F_pert.yaml")), unmodeled_level=0.0)
    best = RO.make_policy(env, f"{STUDENT}:{STAGES[-1][1]}")
    out["bulb"] = []
    for i in (182, 134):
        o, sc = scenario(i)
        st, result, goal = B.run_episode(env, best, sc, o["params"])
        sb, length = B.bulb(o["params"], np.asarray(st[0, :3]))
        out["bulb"].append({"id": i, "params": o["params"], "goal": goal, "fishtail": st, "res": result, "bulb": sb, "lon": length})
        print("bulb", i, result, f"{len(st) * DT:.0f} s", f"bulb {length:.1f} m, {len(sb) * DT:.0f} s", flush=True)
    pickle.dump(out, open(DATA_DIR / "videos.pkl", "wb"))


if __name__ == "__main__":
    for cmd in sys.argv[1:]:
        globals()[cmd]()
