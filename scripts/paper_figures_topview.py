"""Top-view figures of paper2_revised.tex, drawn like the 3D figures (16 Dec 2026): TikZ, the paper's typeface
(STIX), rows with volume and the same tractor, to scale. They replace the matplotlib figures with the same
file name.

  python scripts/paper_figures_topview_data.py     (once)
  python scripts/paper_figures_topview.py [name ...]
  -> docs/overleaf/figures_new/*.{pdf,png,tex}
"""
from __future__ import annotations

import math
import pickle
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np

import paper_figures_tikz as F
from paper_figures_tikz import Camera, path_, footprint, solid, shadow, vehicle3d

DATA_DIR = ROOT / "runs/paper_figures"
F.OUT_DIR = ROOT / "docs/overleaf/figures_new"
F.LATEX_PREAMBLE = r"""\documentclass[tikz,border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{stix}
\usepackage{amsmath}
\usepackage{pgfplots}
\pgfplotsset{compat=1.17}
\usetikzlibrary{arrows.meta,patterns,patterns.meta}
\definecolor{az}{HTML}{1F4E9E}
\definecolor{ro}{HTML}{B2182B}
\definecolor{mo}{HTML}{7A4C9E}
\definecolor{na}{HTML}{D9822B}
\definecolor{ve}{HTML}{1B7F5C}
\definecolor{tu}{HTML}{2A8CA0}
\definecolor{rs}{HTML}{B8497A}
\definecolor{lat}{HTML}{7A5BB0}
\tikzset{legend_ax/.style={anchor=west,text height=1.5ex,text depth=.4ex,inner ysep=0pt}}
\begin{document}
"""
TOP_CAMERA = Camera(-90, 90)
TEXT = 16.5  # cm, text width of the article


def scale_line_widths(s: str, f: float) -> str:
    """Scales the line widths of a drawing."""
    return re.sub(r"line width=([\d.]+)pt", lambda m: f"line width={float(m.group(1)) * f:.3f}pt", s)


def veh(p) -> tuple:
    return p.L, p.width, p.front_overhang, p.rear_overhang


def tractor(pose, delta, v, f=1.0, alfa=1.0) -> str:
    s = shadow(TOP_CAMERA, shadow_points(pose, v)) + "\n" + scale_line_widths(vehicle3d(TOP_CAMERA, pose, delta, v), f)
    return s if alfa == 1 else f"\\begin{{scope}}[transparency group,opacity={alfa}]\n{s}\n\\end{{scope}}"


def shadow_points(pose, v):
    L, W, fo, ro = v
    c, s = math.cos(pose[2]), math.sin(pose[2])
    q = [(x, y, z) for x in (-ro, .75) for y in (-.45, .45) for z in (0, 1.5)] + [(x, y, z) for x in (.75, L + fo) for y in (-.3, .3) for z in (0, .9)] \
        + [(x, y, z) for x in (-.4, .4) for y in (-W / 2, W / 2) for z in (0, .8)]
    return [(pose[0] + c * x - s * y, pose[1] + s * x + c * y, .5 * z) for x, y, z in q]


def row_block(a, b, y0, y1, f=1.0) -> tuple[str, str]:
    """Row seen from above: chamfered edges so that its volume shows."""
    z, r = .95, min(.13, (b - a) * .28)
    V = [(a, y0, 0), (b, y0, 0), (b, y1, 0), (a, y1, 0), (a + r, y0, z), (b - r, y0, z), (b - r, y1 - r, z), (a + r, y1 - r, z)]
    C = [(4, 5, 6, 7), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    return shadow(TOP_CAMERA, [v for v in V]), scale_line_widths(solid(TOP_CAMERA, V, C, (.74, .84, .72), "black!65", .3), f)


def draw_plot(T, crop, y0, y1, f=1.0, cuad=True, edge=True, window=None) -> None:
    """Ground, 1 m grid, rows and field edge. Clips at y1 (the headland continues if the edge is further away).
    With window=(xa, xb) it fills that window (more rows at the sides, grey beyond the edge): panels of equal size."""
    tb = math.tan(math.radians(getattr(crop, "end_angle_deg", 0.0) or 0.0))
    s, xg = crop.row_spacing, crop.n_lanes * crop.row_spacing
    x0, x1 = window or (-crop.x_margin, xg + crop.x_margin)
    lim = (crop.headland_width + crop.y_margin_top) * math.sqrt(1 + tb * tb)
    h0, h1 = min(y1, x0 * tb + lim), min(y1, x1 * tb + lim)
    if window:
        T.append(f"\\fill[black!14] ({x0:.3f},{y0}) rectangle ({x1:.3f},{y1:.3f});")
        T.append(f"\\begin{{scope}}\\clip ({x0:.3f},{y0}) rectangle ({x1:.3f},{y1:.3f});")
        h0, h1 = x0 * tb + lim, x1 * tb + lim
    ground = [(x0, y0), (x1, y0), (x1, h1), (x0, h0)]
    T.append(f"\\fill[black!4] {path_(ground)}--cycle;")
    T.append(f"\\begin{{scope}}\\clip {path_(ground)}--cycle;")
    if cuad:
        for x in np.arange(math.ceil(x0), x1, 1.0):
            T.append(f"\\draw[black!11,line width=.2pt] ({x:.2f},{y0})--({x:.2f},{max(h0, h1):.2f});")
        for y in np.arange(math.ceil(y0), max(h0, h1), 1.0):
            T.append(f"\\draw[black!11,line width=.2pt] ({x0:.2f},{y:.2f})--({x1:.2f},{y:.2f});")
    so, se = [], []
    for i in range(math.floor(x0 / s) - 1, math.ceil(x1 / s) + 1):
        c = (i + .5) * s
        a, b = c - crop.row_width / 2, c + crop.row_width / 2
        if not window and (a < x0 - 1e-6 or b > x1 + 1e-6):
            continue
        q = row_block(a, b, y0 - .5, c * tb, f)
        so.append(q[0]); se.append(q[1])
    T += so + se + ["\\end{scope}"]
    if edge and lim + min(x0 * tb, x1 * tb) <= y1 + 1e-6:
        T.append(f"\\draw[black!65,line width={.6 * f:.2f}pt] ({x0:.3f},{h0:.3f})--({x1:.3f},{h1:.3f});")
    if window:
        T.append("\\end{scope}")


def parts(S, threshold=0.0):
    """Forward and reverse stretches, without repeating stationary instants."""
    v, p = S[:, 3], S[:, :2]
    reverse = np.zeros(len(S), bool)
    u = False
    for i in range(len(S)):
        if abs(v[i]) > .03:
            u = v[i] < 0
        reverse[i] = u
    out, i = [], 0
    for j in range(1, len(S) + 1):
        if j == len(S) or reverse[j] != reverse[i]:
            q = p[max(i - 1, 0):j]
            if len(q) > 1 and np.linalg.norm(np.diff(q, axis=0), axis=1).sum() > .02:
                out.append((bool(reverse[i]), thin_points(q)))
            i = j
    return out


def thin_points(q, d=.06):
    """Drops points closer than d metres to the previous one."""
    r = [q[0]]
    for x in q[1:-1]:
        if np.linalg.norm(x - r[-1]) >= d:
            r.append(x)
    return np.array(r + [q[-1]])


def draw_path(T, q, col="az", w=1.2, reverse=False, halo=True) -> None:
    if halo:
        T.append(f"\\draw[white,line width={w + .9:.2f}pt,line join=round,opacity=.8] {path_(q)};")
    T.append(f"\\draw[{col},line width={w:.2f}pt,line join=round,{'dash pattern=on 2.4pt steer_offset 1.5pt' if reverse else 'line cap=round'}] {path_(q)};")


def meta(T, pose, v, f=1.0) -> None:
    T.append(f"\\draw[black!75,line width={.5 * f:.2f}pt,dash pattern=on 1.8pt off 1.3pt,rounded corners=.6pt] {path_(footprint(pose, v))}--cycle;")


def begin(scale, extra="") -> list[str]:
    return [f"\\begin{{tikzpicture}}[x={scale}cm,y={scale}cm,font=\\footnotesize,>={{Stealth[length=3.2pt,width=2.6pt]}}{extra}]"]


def turn(T, r, y0, y1, f=1.0, w=1.2, ghost=True, window=None) -> None:
    """A full alley-to-alley turn with the tractor at the start (faded) and at arrival."""
    p = r["params"]
    draw_plot(T, p.crop, y0, y1, f, window=window)
    for S in (r["before"], r["after"]):
        if len(S) > 3:
            draw_path(T, thin_points(S[:, :2]), "az", w)
    if ghost:
        e = r["before"][0]
        T.append(tractor(e[:3], e[4], veh(p.vehicle), f, .38))
    for at, q in parts(r["S"]):
        draw_path(T, q, "az", w, at)
    e = r["after"][-1] if len(r["after"]) else r["S"][-1]
    T.append(tractor(e[:3], e[4], veh(p.vehicle), f))


def step_A(D) -> None:
    """(a) the three-segment turn of policy A; (b) the bulb turn, forward only (geometric)."""
    X = pickle.load(open(DATA_DIR / "topview_extra.pkl", "rb"))["bulb"]
    r, scale = D["A"][0], .43
    c, v = r["params"].crop, veh(r["params"].vehicle)
    xg, y0, y1 = c.n_lanes * c.row_spacing, -5.1, 11.6
    window = (xg / 2 - 4.6, xg / 2 + 4.6)
    panel_w = (window[1] - window[0]) * scale
    T = begin(1)
    for k, t in enumerate(("(a) Three-segment turn", "(b) Bulb turn")):
        H = (c.headland_width, X["H"])[k]
        T.append(f"\\begin{{scope}}[shift={{({k * (panel_w + 1.25) - window[0] * scale:.3f},0)}},x={scale}cm,y={scale}cm]")
        if k == 0:
            turn(T, r, y0, y1, .8, 1.15, window=window)
        else:
            draw_plot(T, X["params"].crop, y0, y1, .8, window=window)
            P = X["P"][:, :2]
            draw_path(T, thin_points(np.vstack([[0, -3.4], P, [xg, -2.6]])), "az", 1.15)
            T.append(tractor((0, -3.4, math.pi / 2), 0.0, v, .8, .38))
            T.append(tractor((xg, -2.6, -math.pi / 2), 0.0, v, .8))
        x = window[0] - .4
        T.append(f"\\draw[<->,line width=.4pt] ({x},0)--({x},{H:.2f}) node[midway,left=-1pt] {{$H$}};")
        for y in (0, H):
            T.append(f"\\draw[black!50,line width=.3pt] ({x - .2},{y:.2f})--({window[0]:.2f},{y:.2f});")
        T.append(f"\\draw[<->,line width=.4pt] (0,{y0 - .4})--({xg},{y0 - .4}) node[midway,below=-1pt] {{$d$}};")
        T.append("\\end{scope}")
        T.append(f"\\node[anchor=north,align=center,font=\\footnotesize,inner sep=2pt] at ({k * (panel_w + 1.25) + panel_w / 2:.3f},{(y0 - 1.5) * scale:.3f}) {{{t}\\\\[-1pt]$H={H:.0f}$\\,m}};")
    T.append("\\end{tikzpicture}")
    F.compile_tikz("step_A", "\n".join(T))


def draw_planned_path(T, P, y_ini, w=1.0, y_end=None) -> None:
    """Path not yet driven (grey; reverse dashed), extended into both alleys."""
    P = np.asarray(P)[:, :3]
    u = np.diff(P[:, :2], axis=0)
    at = np.r_[False, u[:, 0] * np.cos(P[:-1, 2]) + u[:, 1] * np.sin(P[:-1, 2]) < 0]
    at[0] = at[1]
    Q = np.vstack([[P[0, 0], y_ini], P[:, :2]] + ([[P[-1, 0], y_end]] if y_end is not None else []))
    at = np.r_[False, at] if y_end is None else np.r_[False, at, False]
    i = 0
    for j in range(1, len(Q) + 1):
        if j == len(Q) or at[j] != at[i]:
            draw_path(T, thin_points(Q[max(i - 1, 0):j], .1), "black!55", w, bool(at[i]))
            i = j


def panel_grid(name, R, captions, width, cols, y0, row_heights, f, w) -> None:
    """Panels of equal size per row (and at the same scale), with the text below."""
    rows = [R[i:i + cols] for i in range(0, len(R), cols)]
    gap = .3
    panel_w = (width - gap * (cols - 1)) / cols
    T = begin(1)
    yb, n = 0.0, 0
    for row, h in zip(rows, row_heights):
        scale = min(min(panel_w / (r["params"].crop.n_lanes * r["params"].crop.row_spacing + 3.2),
                      h / (r["S"][:, 1].max() + 1.0 - y0)) for r in row)
        for k, r in enumerate(row):
            xc = r["params"].crop.n_lanes * r["params"].crop.row_spacing / 2
            window = (xc - panel_w / scale / 2, xc + panel_w / scale / 2)
            x = k * (panel_w + gap)
            T.append(f"\\begin{{scope}}[shift={{({x - window[0] * scale:.3f},{yb - h - y0 * scale:.3f})}},x={scale:.4f}cm,y={scale:.4f}cm]")
            turn(T, r, y0, y0 + h / scale, f, w, window=window)
            T.append("\\end{scope}")
            T.append(f"\\node[anchor=north,align=center,font=\\scriptsize,inner sep=2pt] at ({x + panel_w / 2:.3f},{yb - h:.3f}) {{{captions[n]}}};")
            n += 1
        yb -= h + .36 * (captions[0].count("\\\\") + 1) + .2
    T.append("\\end{tikzpicture}")
    F.compile_tikz(name, "\n".join(T))


def segments(r) -> str:
    s = f"{r['segments']} segment" + ("s" if r["segments"] > 1 else "")
    return s + (f" + {r['adjust']} adjustment" + ("s" if r["adjust"] > 1 else "") if r["adjust"] else "")


def gallery_B(D) -> None:
    R = D["B"]
    R = [R[i] for i in (0, 3, 4, 1, 5, 2)]  # one row with near targets and another with far ones
    tx = [f"$H={r['params'].crop.headland_width:.1f}$\\,m, $d={r['params'].crop.n_lanes}\\times{r['params'].crop.row_spacing:.2f}$\\,m\\\\[-1pt]{segments(r)}" for r in R]
    panel_grid("gallery_B", R, tx, 10.7, 3, -4.9, (3.6, 2.3), .6, .95)


def gallery_C(D) -> None:
    R = D["C"]
    tx = [f"$L={r['params'].vehicle.L:.2f}$\\,m, $\\delta_{{\\max}}={r['params'].vehicle.delta_max_deg:.0f}^\\circ$\\\\[-1pt]"
          f"$\\tau_v={r['params'].vehicle.tau_v:.2f}$\\,s, $\\tau_\\delta={r['params'].vehicle.tau_delta:.2f}$\\,s\\\\[-1pt]"
          f"$R_{{\\min}}={r['params'].vehicle.r_min:.1f}$\\,m\\\\[-1pt]{segments(r)}" for r in R]
    panel_grid("gallery_C", R, tx, 10.7, 3, -4.9, (3.6, 3.6), .6, .95)


def dr_scenarios(D) -> None:
    P = D["scenarios"]
    X = pickle.load(open(DATA_DIR / "topview_extra.pkl", "rb"))["references"]
    y0, gap = -5.6, .3
    a = (TEXT - gap * 3) / 4
    scale = a / max(p.crop.n_lanes * p.crop.row_spacing + 3.2 for p in P)
    top = max(p.crop.headland_width + p.crop.y_margin_top for p in P) + .6
    T = begin(1)
    for k, p in enumerate(P):
        c, v = p.crop, p.vehicle
        xg, x = c.n_lanes * c.row_spacing, k * (a + gap)
        window = (xg / 2 - a / scale / 2, xg / 2 + a / scale / 2)
        T.append(f"\\begin{{scope}}[shift={{({x - window[0] * scale:.3f},0)}},x={scale:.4f}cm,y={scale:.4f}cm]")
        draw_plot(T, c, y0, top, .7, window=window)
        draw_planned_path(T, X[k], -4.6, .95, -1.6)
        meta(T, (xg, -1.6, -math.pi / 2), veh(v), 1.1)
        T.append(tractor((0, -4.6, math.pi / 2), 0.0, veh(v), .6))
        T.append("\\end{scope}")
        T.append(f"\\node[anchor=north,align=center,font=\\scriptsize,inner sep=2pt] at ({x + a / 2:.3f},{y0 * scale:.3f}) {{"
                 f"$H={c.headland_width:.1f}$\\,m, $d={c.n_lanes}\\times{c.row_spacing:.2f}$\\,m\\\\[-1pt]$L={v.L:.2f}$\\,m, $\\delta_{{\\max}}={v.delta_max_deg:.0f}^\\circ$, $R_{{\\min}}={v.r_min:.1f}$\\,m}};")
    T.append("\\end{tikzpicture}")
    F.compile_tikz("dr_scenarios", "\n".join(T))


def oblique_row_end(D) -> None:
    scale, gap = .335, .5
    T, x = begin(1), 0.0
    for o in D["oblique"]:
        p = o["params"]
        c, v = p.crop, p.vehicle
        tb = math.tan(math.radians(o["ang"]))
        xg = c.n_lanes * c.row_spacing
        x0, x1 = -c.x_margin, xg + c.x_margin
        T.append(f"\\begin{{scope}}[shift={{({x + c.x_margin * scale:.3f},0)}},x={scale}cm,y={scale}cm]")
        draw_plot(T, c, -6.6, 9.6, .7, window=(x0, x1))
        T.append(f"\\draw[black!70,line width=.5pt,densely dotted] ({x0},{x0 * tb:.3f})--({x1},{x1 * tb:.3f});")
        g = o["goal"]
        draw_planned_path(T, o["plan"], -4.4, 1.05, g[1] - 1.4)
        T.append(tractor((0, -4.4, math.pi / 2), 0.0, veh(v), .7))
        meta(T, (g[0], g[1] - 1.4, g[2]), veh(v), 1.1)
        if abs(o["ang"]) > 0:  # angle beta, measured by the right edge
            R = x1 - .75
            T.append(f"\\draw[ro,line width=.4pt] (1.0,0)--({x1:.2f},0);\\draw[ro,line width=.6pt] ({R:.3f},0) arc (0:{o['angle']:.0f}:{R:.3f});")
            T.append(f"\\node[ro,font=\\scriptsize,fill=black!4,inner sep=.8pt] at ({x1 - .42:.2f},{.5 * R * math.sin(math.radians(o['angle'])):.2f}) {{$\\beta$}};")
        T.append("\\end{scope}")
        t = f"{o['angle']:+.0f}".replace("+0", "0").replace("-0", "0")
        T.append(f"\\node[anchor=north,font=\\footnotesize] at ({x + (x1 - x0) * scale / 2:.3f},{-6.6 * scale:.3f}) {{$\\beta={t}^\\circ$}};")
        x += (x1 - x0) * scale + gap
    T.append("\\end{tikzpicture}")
    F.compile_tikz("oblique_row_end", "\n".join(T))


MODES = {"own": "az", "otra": "mo", "stopped": "ro", "reversing": "na"}


def rollout_improvements(D) -> None:
    d = pickle.load(open(ROOT / "runs/rollout/visualisation.pkl", "rb"))
    tit = ["F\\textsubscript{pert}", "+ simulate\\\\[-1pt]10 policies", "+ 70 policies", "+ identified\\\\[-1pt]vehicle", "+ back up\\\\[-1pt]and retry"]
    reg = {"id": "in distribution", "ood_dynamics": "new vehicle", "ood_geometry": "new vineyard", "ood_joint": "new vineyard and vehicle", "feasibility_edge": "feasibility edge"}
    outcome_style = {"success": ("completed", "ve"), "collision": ("collision", "ro"), "timeout": ("time out", "na!80!black")}
    cell, height, y0 = 3.12, 3.05, -2.7
    T = begin(1)
    for k, t in enumerate(tit):
        T.append(f"\\node[anchor=south,align=center,font=\\footnotesize,inner sep=2pt] at ({(k + .5) * cell:.3f},.05) {{{t}}};")
    for i, sid in enumerate(d["ids"]):
        recs = [d["rec"][(e, sid)] for e in d["stages"]]
        c, v = recs[0]["params"].crop, recs[0]["params"].vehicle
        panel_w, panel_h = cell - .22, height - .42
        top = max(r["state"][:, 1].max() for r in recs) + 1.6
        scale = min(panel_w / (c.n_lanes * c.row_spacing + 3.2), panel_h / (top - y0))
        top, xc0 = y0 + panel_h / scale, c.n_lanes * c.row_spacing / 2
        window = (xc0 - panel_w / scale / 2, xc0 + panel_w / scale / 2)
        yb = -i * (height + .12)
        T.append(f"\\node[rotate=90,anchor=south,align=center,font=\\scriptsize] at (-.05,{yb - (top - y0) * scale / 2:.3f}) {{scenario {sid}\\\\[-1pt]{reg[recs[0]['regime']]}}};")
        for k, r in enumerate(recs):
            S, mode = r["state"], np.array(r["mode"])
            xc = (k + .5) * cell
            T.append(f"\\begin{{scope}}[shift={{({xc - xc0 * scale:.3f},{yb - top * scale:.3f})}},x={scale:.4f}cm,y={scale:.4f}cm]")
            draw_plot(T, c, y0, top, .55, window=window)
            meta(T, r["goal"], veh(v), .9)
            j = 1
            while j < len(S):
                e = j
                while e < len(S) and mode[e] == mode[j]:
                    e += 1
                q = S[j - 1:e, :2]
                if np.linalg.norm(np.diff(q, axis=0), axis=1).sum() > .01:
                    draw_path(T, thin_points(q, .05), MODES[mode[j]], .95, False, False)
                j = e
            T.append(tractor(S[-1, :3], S[-1, 4], veh(v), .5))
            T.append("\\end{scope}")
            n, col = outcome_style[r["res"]]
            T.append(f"\\node[anchor=north,font=\\scriptsize,text={col},inner sep=2pt] at ({xc:.3f},{yb - (top - y0) * scale:.3f}) {{{n}}};")
    y = -len(d["ids"]) * (height + .12) - .1
    X = 1.3
    for (m, col), n, item_w in zip(MODES.items(), ("own policy", "another policy of the pool", "stopped", "reversing for recovery"), (3.0, 4.6, 2.5, 4)):
        T.append(f"\\draw[{col},line width=1.4pt] ({X:.2f},{y:.2f})--+(.55,0);\\node[legend_ax] at ({X + .58:.2f},{y:.2f}) {{{n}}};")
        X += item_w
    T.append("\\end{tikzpicture}")
    F.compile_tikz("rollout_improvements", "\n".join(T))


RGB_TO_TIKZ = {(59, 111, 216): "az", (142, 91, 214): "mo", (224, 123, 57): "na", (209, 79, 122): "rs", (42, 163, 184): "tu", (0, 168, 107): "ve"}


class _C:  # stand-alone vineyard for the diagram
    def __init__(self, s, n, H=99.0, xm=2.0, top=0.0):
        self.row_spacing, self.n_lanes, self.headland_width, self.x_margin, self.y_margin_top, self.row_width = s, n, H, xm, top, .5


def draw_cross(T, x, y, r=.2) -> None:
    for col, w in (("white", 2.6), ("ro", 1.4)):
        T.append(f"\\draw[{col},line width={w}pt,line cap=round] ({x:.3f},{y:.3f}) +(-{r},-{r})--+({r},{r}) +(-{r},{r})--+({r},-{r});")


def translator_precision(n: int) -> np.ndarray:
    """Median error of the translators (latent -> position), measured as drawn (displacement from the command),
    on unseen scenarios, interpolated to n points from 0 to 5 s (paper_figures.py relative_error)."""
    e = np.load(DATA_DIR / "translator_error_rel.npz")["median"].mean(0)
    return np.interp(np.linspace(0, len(e) - 1, n), np.arange(len(e)), e)


def spread_fan(Q, layers=12, op=.07, extra=.25, width=None) -> list[str]:
    """What several models imagine for the same command, Q (model, step, 2): a band that starts at the command and
    widens with the spread between them (2 standard deviations on each side of the mean path), made of faint layers
    so that the edge is translucent. It ends where the imagined path ends (5 s)."""
    c = Q.mean(0)
    sd = np.sqrt(((Q - c) ** 2).sum(-1).mean(0))
    a = 2 * sd + extra * np.linspace(0, 1, len(c)) ** 1.5 if width is None else np.asarray(width, float)  # half-width
    step = np.r_[1.0, np.linalg.norm(np.diff(c, axis=0), axis=1)]
    k = np.flatnonzero(step > 2e-3)  # drop repeated points (stopped or finished): they have no direction
    c, a = c[k], a[k]
    d = np.gradient(c, axis=0)
    d = np.array([d[max(0, t - 3):t + 4].mean(0) for t in range(len(d))])  # smoothed direction
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    for t in range(1, len(n)):  # no side flips when changing gear
        if n[t] @ n[t - 1] < 0:
            n[t] = -n[t]
    out = []
    for f in np.linspace(1, .08, layers):
        P = np.vstack([c + f * a[:, None] * n, (c - f * a[:, None] * n)[::-1]])
        out.append(f"\\fill[lat,opacity={op}] {path_(P)}--cycle;")
    return out


def graphical_abstract_own_sim(D) -> None:
    """Version of the morning of 17 Dec (own simulator). The three stages of the article in the same headland, with simulated paths: a single policy, the planner
    (whole turns of the 10 E_pert policies) and the world model (5 s imagined at three moments of the turn)."""
    case = next(q for q in pickle.load(open(DATA_DIR / "cover.pkl", "rb")) if sum(r["collides"] for r in q["R"]) == 3)
    X, cx = case["R"], case["params"].crop
    failed_runs = [q for q in X if q["collides"]]
    good_runs = sorted((q for q in X if q["ok"]), key=lambda q: (q["segments"], len(q["S"])))
    W = pickle.load(open(DATA_DIR / "imaginadas_580.pkl", "rb"))
    W3 = pickle.load(open(DATA_DIR / "imaginadas3_580.pkl", "rb"))
    Rv = pickle.load(open(DATA_DIR / "pool.pkl", "rb"))["R"]
    assert np.allclose(W3["S"], W["S"]) and np.allclose(pickle.load(open(DATA_DIR / "pool.pkl", "rb"))["ini"], case["ini"])
    v = (1.69, 1.23, .315, .315)
    c, scale, y0, y1 = W["par"].crop, .54, -4.6, 7.4
    xg, window = 2.5, (1.25 - 4.45, 1.25 + 4.45)
    panel_w, gap = (window[1] - window[0]) * scale, .55
    T = begin(1)
    with_entry = lambda S, y=-3.4: np.vstack([[S[0, 0], y], S[:, :2]])  # noqa: E731
    for k, t in enumerate(("(a) Single policy\\\\[-1pt]drives the turn it learned", "(b) Planner\\\\[-1pt]simulates the whole turn of each policy",
                           "(c) World model\\\\[-1pt]imagines the next 5\\,s, every 0.5\\,s")):
        T.append(f"\\begin{{scope}}[shift={{({k * (panel_w + gap) - window[0] * scale:.3f},0)}},x={scale}cm,y={scale}cm]")
        draw_plot(T, cx if k < 2 else c, y0, y1, .8, window=window)
        if k == 0:
            meta(T, (xg, -1.6, -math.pi / 2), v, 1.2)
        T.append(tractor((0, -3.4, math.pi / 2), 0.0, v, .8, .38))
        if k == 0:
            S = failed_runs[0]["S"]
            for at, q in parts(S):
                draw_path(T, q, "az", 1.2, at)
            draw_path(T, with_entry(S[:1]), "az", 1.2)
            ended = S[-1]
        elif k == 1:  # the whole turn of each policy in the pool (pool.pkl), from the same start
            for q in Rv:
                draw_path(T, thin_points(with_entry(q["S"])), "black!38", .35, halo=False)
            contact_points = []  # contact point with the row, without repeating those close together
            for q in [q for q in Rv if q["collides"] and q["contact_point"] is not None]:
                if all(math.dist(q["contact_point"], g) > .4 for g in contact_points):
                    contact_points.append(q["contact_point"])
            S, ended = good_runs[0]["S"], good_runs[0]["after"][-1]
            draw_path(T, with_entry(S[:1]), "az", 1.2)
            for at, q in parts(S):
                draw_path(T, q, "az", 1.2, at)
            draw_path(T, thin_points(good_runs[0]["after"][:, :2]), "az", 1.2)
        else:
            S = W["S"]
            ended = S[-1]
            m = W3["M"][0]  # a single decision: what the three models imagine for the three proposals, up to 5 s
            T += spread_fan(m["Q"].reshape(-1, *m["Q"].shape[2:])[:, :, :2])
            for q in m["Q"].mean(1):  # the three proposals, each with the mean of what the three models imagine
                T.append(f"\\draw[black!50,line width=.5pt,line join=round] {path_(q[::4, :2])};")
            draw_path(T, with_entry(S[:1]), "az", 1.2)
            for at, q in parts(S):
                draw_path(T, q, "az", 1.2, at)
        T.append(tractor(ended[:3], ended[4], v, .8))
        if k == 0:
            draw_cross(T, *failed_runs[0]["contact_point"])
        T.append("\\end{scope}")
        T.append(f"\\node[anchor=north,align=center,font=\\footnotesize,inner sep=3pt] at ({k * (panel_w + gap) + panel_w / 2:.3f},{y0 * scale:.3f}) {{{t}}};")
    y, x = y0 * scale - 1.35, 2.6
    for col, w, t, d in (("az", 1.4, "driven", 2.4), ("black!42", .9, "option", 2.2)):
        T.append(f"\\draw[{col},line width={w}pt] ({x:.2f},{y:.2f})--+(.6,0);\\node[legend_ax] at ({x + .65:.2f},{y:.2f}) {{{t}}};")
        x += d
    t = np.linspace(0, 1, 12)[:, None]
    T += spread_fan(np.stack([np.hstack([x + .05 + .5 * t, y + d * t ** 1.5]) for d in (-.07, 0, .07)]), extra=0)
    T.append(f"\\node[legend_ax] at ({x + .65:.2f},{y:.2f}) {{imagined in latent space}};")
    x += 4.4
    draw_cross(T, x + .1, y, .09)
    T.append(f"\\node[legend_ax] at ({x + .3:.2f},{y:.2f}) {{collision}};")
    x += 2.2
    T.append(f"\\draw[black!75,line width=.6pt,dash pattern=on 1.8pt off 1.3pt] ({x:.2f},{y - .11:.2f}) rectangle +(.5,.22);\\node[legend_ax] at ({x + .55:.2f},{y:.2f}) {{target alley}};")
    T.append("\\end{tikzpicture}")
    F.compile_tikz("graphical_abstract", "\n".join(T))


def row_contact_point(q, p) -> tuple[float, float] | None:
    """Point where the vehicle footprint at pose q overlaps a row (None if it does not)."""
    from headland_rl.envs.geometry import footprint_points

    s, rw = p.crop.row_spacing, p.crop.row_width
    P = footprint_points(*q[:3], p)[:, :2]
    P = P[P[:, 1] < 0]  # rows start at y = 0
    d = np.abs((P[:, 0] / s - .5) - np.round(P[:, 0] / s - .5)) * s
    return tuple(P[np.argmin(d)]) if len(P) and d.min() < rw / 2 + .02 else None  # the deepest point


def graphical_abstract(D) -> None:
    """The three stages of the article in the same MuJoCo scenario, field terrain (eval_set_v12, no. 484, where in the
    final exam the single policy and the planner collide and the world model arrives; scripts/paper_figures_cover_mujoco.py
    reproduces it locally). (b): the options the planner simulates at its first decision; (c): what the
    three models imagine at theirs."""
    from headland_rl.envs.params import CropParams, EpisodeParams, VehicleParams

    case = pickle.load(open(DATA_DIR / "portada_mj_484.pkl", "rb"))
    sc = case["scen"]["params"]
    p = EpisodeParams(vehicle=VehicleParams(**sc["vehicle"]), crop=CropParams(**sc["crop"]))
    v = veh(p.vehicle)
    c = p.crop
    xg = c.n_lanes * c.row_spacing
    scale, y0, y1 = .392, -3.6, c.headland_width + c.y_margin_top
    window = (-1.8, 11.2)
    panel_w, gap = (window[1] - window[0]) * scale, .55
    T = begin(1)
    start = case["fpert"]["S"][0]
    with_entry = lambda S: np.vstack([[S[0, 0], y0 + .3], S[:, :2]])  # noqa: E731  # arrives along its alley
    for k, (system, t) in enumerate((("fpert", "(a) Single policy\\\\[-1pt]drives the turn it learned"),
                                  ("round8", "(b) Planner\\\\[-1pt]simulates the whole turn of each policy"),
                                  ("ss10_r", "(c) World model\\\\[-1pt]imagines the next 5\\,s, every 0.5\\,s"))):
        T.append(f"\\begin{{scope}}[shift={{({k * (panel_w + gap) - window[0] * scale:.3f},0)}},x={scale}cm,y={scale}cm]")
        draw_plot(T, c, y0, y1, .8, window=window)
        meta(T, (xg, -.45, -math.pi / 2), v, 1.2)
        T.append(tractor((start[0], y0 + .35 + v[3], math.pi / 2), 0.0, v, .8, .38))  # starts from inside the alley
        S = case[system]["S"]
        if system == "round8":  # each option of its first decision, up to where it ends in its simulation
            X = case["round8"]["X"]
            for q in X:
                n = int(np.argmax(q[:, 3] != 0)) + 1 if (q[:, 3] != 0).any() else len(q)
                draw_path(T, thin_points(q[:n, :2]), "black!38", .35, halo=False)
        if system == "ss10_r":  # one decision: the chosen command, imagined by each model (thin lines); the fan is the
            # precision with which positions can be read from the imagination (translator error), not the models' uncertainty
            m = case["ss10_r"]["M"]
            Qj = m["Q"][m["j"], :, :, :2]
            imag = spread_fan(Qj, width=translator_precision(Qj.shape[1]))
        draw_path(T, with_entry(S[:1]), "az", 1.2)
        if len(case[system].get("after", [])):  # after arriving, continues into the alley (the exam's 3 m check)
            Lg = case[system]["after"]
            inside = Lg[:, 1] + (v[0] + v[2]) * np.sin(Lg[:, 2]) >= y0 + .1  # until the nose reaches the bottom of the panel
            S = np.vstack([S, Lg[:int(np.argmin(inside)) if not inside.all() else len(Lg)]])
        for at, q in parts(S):
            draw_path(T, q, "az", 1.2, at)
        if system == "ss10_r":  # on top of the path, which almost matches the imagined one
            T += imag
        T.append(tractor(S[-1][:3], S[-1][4], v, .8))
        if case[system]["row"]["collided"]:
            g = row_contact_point(S[-1], p)
            if g is not None:
                draw_cross(T, *g)
        T.append("\\end{scope}")
        T.append(f"\\node[anchor=north,align=center,font=\\footnotesize,inner sep=3pt] at ({k * (panel_w + gap) + panel_w / 2:.3f},{y0 * scale:.3f}) {{{t}}};")
    y, x = y0 * scale - 1.35, 2.6
    for col, w, t, d in (("az", 1.4, "driven", 2.4), ("black!42", .9, "option", 2.2)):
        T.append(f"\\draw[{col},line width={w}pt] ({x:.2f},{y:.2f})--+(.6,0);\\node[legend_ax] at ({x + .65:.2f},{y:.2f}) {{{t}}};")
        x += d
    t = np.linspace(0, 1, 12)[:, None]
    T += spread_fan(np.stack([np.hstack([x + .05 + .5 * t, y + d * t ** 1.5]) for d in (-.07, 0, .07)]), extra=0)
    T.append(f"\\node[legend_ax] at ({x + .65:.2f},{y:.2f}) {{imagined in latent space}};")
    x += 4.4
    draw_cross(T, x + .1, y, .09)
    T.append(f"\\node[legend_ax] at ({x + .3:.2f},{y:.2f}) {{collision}};")
    x += 2.2
    T.append(f"\\draw[black!75,line width=.6pt,dash pattern=on 1.8pt off 1.3pt] ({x:.2f},{y - .11:.2f}) rectangle +(.5,.22);\\node[legend_ax] at ({x + .55:.2f},{y:.2f}) {{target alley}};")
    T.append("\\end{tikzpicture}")
    F.compile_tikz("graphical_abstract", "\n".join(T))


AXIS_STYLE = ("axis lines=left,axis line style={line width=.45pt,-},tick style={line width=.4pt,black!70},tick align=outside,ymajorgrids,"
       "grid style={black!10,line width=.3pt},legend cell align=left,legend style={draw=none,fill=none,font=\\scriptsize,/tikz/every even column/.append style={column sep=5pt}},"
       "tick label style={font=\\scriptsize},label style={font=\\footnotesize}")


def rollout_regimes(D) -> None:
    from overleaf_figures import row_list, run_dir

    reg = [("id", "in distrib."), ("ood_geometry", "new\\\\vineyard"), ("ood_dynamics", "new\\\\vehicle"), ("ood_joint", "vineyard\\\\+ vehicle"),
           ("feasibility_edge", "feasibility\\\\edge"), ("nominal", "nominal\\\\+ noise")]
    variants = [("F_pert", "F\\textsubscript{pert}", "black!30"), ("enorme_hip", "70 policies + several vehicles", "az!35"),
                ("enorme_filtro_mu", "+ identified vehicle", "az!68"), ("recovery_reverse", "+ back up and retry", "az!100!black")]
    data = {v: [row_list(run_dir(v, s, "0.5")) for s in range(10)] for v, _, _ in variants}
    T = ["\\begin{tikzpicture}", f"\\begin{{axis}}[{AXIS_STYLE},width=8.6cm,height=5.0cm,ybar=0pt,bar width=5.1pt,ymin=0,ymax=105,xmin=-.55,xmax=5.55,"
         "xtick={0,...,5},xticklabels={" + ",".join(f"{{{t}}}" for _, t in reg) + "},x tick label style={align=center,font=\\scriptsize},"
         "ylabel={completed (\\%)},legend columns=2,legend style={at={(.5,1.03)},anchor=south},area legend,xtick style={draw=none}]"]
    for v, n, c in variants:
        val = [100 * np.mean([r["success"] == "1" for R in data[v] for r in R if r["feasible"] == "1" and r["regime"] == g]) for g, _ in reg]
        print(v, np.round(val, 1))
        T.append(f"\\addplot[fill={c},draw=white,line width=.25pt] coordinates {{" + " ".join(f"({i},{x:.2f})" for i, x in enumerate(val)) + f"}};\\addlegendentry{{{n}}}")
    T += ["\\end{axis}", "\\end{tikzpicture}"]
    F.compile_tikz("rollout_regimes", "\n".join(T))


def filter_error(D) -> None:
    t = [1, 3, 6, 10, 15, 20]  # numbers from scripts/overleaf_figures.py (test of 12 Nov)
    S = [("F\\textsubscript{pert}, level 0", "az", "densely dashed", [0.151, 0.075, 0.138, 0.116, 0.102, 0.101]),
         ("F\\textsubscript{pert}, level 1", "ro", "densely dashed", [0.220, 0.123, 0.169, 0.153, 0.141, 0.153]),
         ("particle filter, level 0", "az", "solid", [0.103, 0.048, 0.033, 0.022, 0.016, 0.013]),
         ("particle filter, level 1", "ro", "solid", [0.152, 0.087, 0.067, 0.054, 0.033, 0.027])]
    T = ["\\begin{tikzpicture}", f"\\begin{{axis}}[{AXIS_STYLE},width=8.6cm,height=5.0cm,xmin=0,xmax=21,ymin=0,ymax=.24,xtick={{0,5,10,15,20}},"
         "ytick={0,.05,.1,.15,.2},yticklabel style={/pgf/number format/fixed,/pgf/number format/precision=2,/pgf/number format/fixed zerofill},"
         "xlabel={time driving (s)},ylabel={estimation error},legend columns=2,legend style={at={(.5,1.03)},anchor=south}]"]
    for n, c, e, y in S:
        T.append(f"\\addplot[{c},{e},line width=.9pt,mark=*,mark size=1.3pt,mark options={{solid,fill={'white' if e != 'solid' else c}}}] coordinates {{" + " ".join(f"({a},{b})" for a, b in zip(t, y)) + f"}};\\addlegendentry{{{n}}}")
    T += ["\\end{axis}", "\\end{tikzpicture}"]
    F.compile_tikz("filter_error", "\n".join(T))


ALL = [graphical_abstract, step_A, dr_scenarios, oblique_row_end, gallery_B, gallery_C, rollout_improvements, rollout_regimes, filter_error]

if __name__ == "__main__":
    F.OUT_DIR.mkdir(parents=True, exist_ok=True)
    D = pickle.load(open(DATA_DIR / "topview.pkl", "rb"))
    for g in ALL:
        if len(sys.argv) < 2 or g.__name__ in sys.argv[1:]:
            g(D); print("->", g.__name__, flush=True)
