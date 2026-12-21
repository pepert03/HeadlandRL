"""Paper figures drawn in TikZ: LaTeX typeface, thin strokes and fully vector (16 Dec 2026).

  python scripts/paper_figures_tikz.py            both figures (data from paper_figures_data.py and paper_figures.py)
  -> docs/overleaf/figure_samples/{imagined_figure,repeated_runs}.{tex,pdf,png}
"""
from __future__ import annotations

import json
import math
import pickle
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import numpy as np

DATA_DIR, OUT_DIR = ROOT / "runs/paper_figures", ROOT / "docs/overleaf/figure_samples"
LATEX_PREAMBLE = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{amsmath}
\usetikzlibrary{arrows.meta,patterns,patterns.meta}
\definecolor{az}{HTML}{1F4E9E}
\definecolor{lat}{HTML}{7A5BB0}
\definecolor{ro}{HTML}{B2182B}
\tikzset{leg/.style={anchor=west,text height=1.5ex,text depth=.4ex,inner ysep=0pt}}
\begin{document}
"""


def compile_tikz(name: str, body: str, dpi: int = 300) -> None:
    (OUT_DIR / f"{name}.tex").write_text(LATEX_PREAMBLE + body + "\n\\end{document}\n", encoding="utf-8", newline="\n")
    r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=OUT_DIR,
                       capture_output=True, text=True, errors="replace")
    if r.returncode:
        raise RuntimeError(r.stdout[-2500:])
    subprocess.run(["pdftoppm", "-r", str(dpi), "-png", "-singlefile", f"{name}.pdf", name], cwd=OUT_DIR, check=True)
    for e in ("aux", "log"):
        (OUT_DIR / f"{name}.{e}").unlink(missing_ok=True)


def path_(p) -> str:
    return "--".join(f"({a:.3f},{b:.3f})" for a, b in np.asarray(p))


def rgb(c) -> str:
    return "{rgb,255:red,%d;green,%d;blue,%d}" % tuple(int(round(255 * x)) for x in c[:3])


# ------------------------------------------------------------------ 3D drawing in parallel projection
class Camera:
    def __init__(self, az: float, el: float):
        a, e = math.radians(az), math.radians(el)
        self.d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])  # towards the viewer
        self.r = np.array([-math.sin(a), math.cos(a), 0.0])
        self.u = np.cross(self.d, self.r)

    def __call__(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))
        if P.shape[1] == 2:
            P = np.c_[P, np.zeros(len(P))]
        return np.c_[P @ self.r, P @ self.u]


LIGHT_DIR = np.array([-.45, -.35, .82]) / np.linalg.norm([-.45, -.35, .82])


def solid(cam, verts, faces, color, edge_colour="black!75", lw=.35) -> str:
    """Visible faces of a convex solid, each shaded according to how the light hits it."""
    V, out = np.asarray(verts, float), []
    cen = V.mean(0)
    for c in faces:
        p = V[list(c)]
        n = np.cross(p[1] - p[0], p[2] - p[0])
        n = n / (np.linalg.norm(n) + 1e-12)
        if n @ (p.mean(0) - cen) < 0:
            n = -n
        if n @ cam.d <= 1e-6:
            continue
        t = .70 + .30 * max(0.0, float(n @ LIGHT_DIR))
        edge = edge_colour if edge_colour != "none" else rgb(np.clip(np.array(color) * t, 0, 1))
        out.append((float(p.mean(0) @ cam.d), f"\\filldraw[fill={rgb(np.clip(np.array(color) * t, 0, 1))},draw={edge},line width={lw}pt,"
                    f"line join=round] {path_(cam(p))}--cycle;"))
    return "\n".join(s for _, s in sorted(out))


def prism(profile, y0, y1):
    """(x, z) extruded along y."""
    n = len(profile)
    v = [(x, y, z) for y in (y0, y1) for x, z in profile]
    return v, [tuple(range(n)), tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]


PANEL_COLOUR, DARK_COLOUR, RIM_COLOUR = (.74, .79, .85), (.42, .43, .45), (.93, .93, .91)


def wheel(cam, M, x, y, r, w, turn=0.0) -> str:
    """Tyre with tread lugs, sidewall and rim."""
    n = 40
    t = np.linspace(0, 2 * math.pi, n + 1)[:-1]
    cg, sg = math.cos(turn), math.sin(turn)
    def ring(rr, yy):
        return np.array(M([(x + cg * rr * math.cos(a) - sg * yy, y + sg * rr * math.cos(a) + cg * yy, r + rr * math.sin(a)) for a in t]))
    A, B = ring(r, -w / 2), ring(r, w / 2)
    V = np.vstack([A, B])
    q = [solid(cam, V, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)], (.34, .35, .37), "none", .1)]
    cen = V.mean(0)
    for i in range(0, n, 2):  # lugs: short lines on the tread
        m = (A[i] + B[i]) / 2
        if (m - cen) @ cam.d > .02:
            q.append(f"\\draw[black!85,line width=.3pt] {path_(cam([A[i], (A[(i + 1) % n] + B[(i + 1) % n]) / 2, B[i]]))};")
    q.append(solid(cam, V, [tuple(range(n)), tuple(range(n, 2 * n))], (.42, .43, .45), "black!85", .35))
    s = 1 if np.dot(B.mean(0) - A.mean(0), cam.d) > 0 else -1
    q.append(f"\\filldraw[fill={rgb(RIM_COLOUR)},draw=black!80,line width=.3pt] {path_(cam(ring(.58 * r, s * w / 2)))}--cycle;")
    q.append(f"\\filldraw[fill=black!25,draw=black!80,line width=.25pt] {path_(cam(ring(.20 * r, s * w / 2)))}--cycle;")
    return "\n".join(q)


def vehicle3d(cam, pose, delta, veh) -> str:
    """Vineyard tractor with the wheelbase, width and overhangs of the simulated vehicle."""
    L, W, fo, ro = veh
    c, s = math.cos(pose[2]), math.sin(pose[2])
    M = lambda v: [(pose[0] + c * x - s * y, pose[1] + s * x + c * y, z) for x, y, z in v]  # noqa: E731
    side = float(np.dot((-s, c, 0), cam.d))  # >0: the left side is visible
    nose_vis = float(np.dot((c, s, 0), cam.d))  # >0: the nose is visible
    def pr(profile, y0, y1, col, lw=.35):
        v, f = prism(profile, y0, y1)
        return solid(cam, M(v), f, col, lw=lw)
    rt, rd, wt, wd = .47, .31, .26, .20
    yt, yd = W / 2 - wt / 2, W / 2 - wd / 2 - .02
    def wheels(sg):
        rear, front = wheel(cam, M, 0, sg * yt, rt, wt), wheel(cam, M, L, sg * yd, rd, wd, delta)
        a, b2 = sg * (W / 2 - wt - .01), sg * (W / 2 + .01)
        arc = [(.56 * math.cos(q), .47 + .56 * math.sin(q)) for q in np.linspace(math.radians(22), math.radians(122), 9)]
        pieces = []  # mudguard: curved panel over the rear wheel
        for (xa, za), (xb, zb) in zip(arc[:-1], arc[1:]):
            q = np.array(M([(xa, a, za), (xb, a, zb), (xb, b2, zb), (xa, b2, za)]))
            nn = np.array(M([((xa + xb) / 2, 0, (za + zb) / 2)])[0]) - np.array(M([(0, 0, .47)])[0])
            nn = nn / np.linalg.norm(nn)
            tt = .70 + .30 * max(0.0, float(abs(nn @ LIGHT_DIR)))
            col = rgb(np.array(PANEL_COLOUR) * tt)
            pieces.append((float(q.mean(0) @ cam.d), f"\\filldraw[fill={col},draw={col},line width=.2pt] {path_(cam(q))}--cycle;"))
        outline = [(x, a, z) for x, z in arc] + [(x, b2, z) for x, z in reversed(arc)]
        guard = "\n".join(z for _, z in sorted(pieces)) + f"\n\\draw[black!75,line width=.35pt,line join=round] {path_(cam(M(outline)))}--cycle;"
        rear = rear + "\n" + guard
        return rear + "\n" + front if nose_vis > 0 else front + "\n" + rear
    m = .245  # half-width of the bonnet
    chassis = pr([(-.10, .34), (-.10, .62), (L + .12, .56), (L + .12, .34)], -.17, .17, DARK_COLOUR)
    axle = pr([(L - .06, .26), (L - .06, .38), (L + .06, .38), (L + .06, .26)], -yd, yd, DARK_COLOUR)
    x1 = L + fo
    bonnet = pr([(.74, .56), (.74, 1.08), (x1 - .22, .98), (x1 - .04, .88), (x1, .74), (x1, .50)], -m, m, PANEL_COLOUR)
    for k in range(3):  # side vents
        yy = (m if side > 0 else -m)
        bonnet += f"\\draw[black!70,line width=.3pt] {path_(cam(M([(1.05 + .13 * k, yy, .68), (1.05 + .13 * k, yy, .90)])))};"
    if nose_vis > .02:  # grille and headlights
        bonnet += f"\\filldraw[fill=black!60,draw=black!75,line width=.25pt] {path_(cam(M([(x1 + .002, -.15, .53), (x1 + .002, .15, .53), (x1 + .002, .15, .72), (x1 + .002, -.15, .72)])))}--cycle;"
    tube = pr([(1.28, .98), (1.28, 1.50), (1.34, 1.50), (1.34, .98)], .13, .19, DARK_COLOUR, .3)
    b0, b1, h, hz = -.26, .76, .37, 1.62  # cab
    cab_base = pr([(b0, .55), (b0, .92), (b1, .92), (b1, .55)], -h, h, PANEL_COLOUR)
    ab = [(b0, .92), (b1, .92)]
    ar = [(b0 + .07, hz), (b1 - .13, hz)]
    vc = np.array([(x, y * h, z) for x, z in ab for y in (-1, 1)] + [(x, y * h * .92, z) for x, z in ar for y in (-1, 1)])
    fc = [(0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    cab_walls = solid(cam, M(vc), fc, (.30, .34, .38))
    for face in fc:
        p = vc[list(face)]; pc = p.mean(0)
        n = np.cross(p[1] - p[0], p[2] - p[0]); n = n / np.linalg.norm(n)
        n = n if n @ (pc - vc.mean(0)) > 0 else -n
        nw = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1], n[2]])
        if nw @ cam.d > 1e-6:
            tt = .80 + .20 * max(0.0, float(nw @ LIGHT_DIR))
            cab_walls += f"\n\\filldraw[fill={rgb(np.array((.80, .88, .93)) * tt)},draw=black!75,line width=.25pt,line join=round] {path_(cam(M(pc + (p - pc) * .84)))}--cycle;"
    roof = pr([(b0 - .02, hz), (b0 + .02, hz + .10), (b1 - .10, hz + .10), (b1 - .02, hz)], -h - .03, h + .03, (.93, .93, .94))
    cab = cab_base + "\n" + cab_walls + "\n" + roof
    nose = bonnet + "\n" + tube
    far, near = (-1, 1) if side > 0 else (1, -1)
    centre = [cab, nose] if nose_vis > 0 else [nose, cab]
    return "\n".join([wheels(far), axle, chassis, *centre, wheels(near)])


def shadow(cam, pts) -> str:
    """Shadow on the ground: the hull of the points projected along the light."""
    from scipy.spatial import ConvexHull

    P = np.asarray(pts, float)
    g = P[:, :2] - LIGHT_DIR[:2] / LIGHT_DIR[2] * P[:, 2:]
    g = g[ConvexHull(g).vertices]
    return f"\\fill[black,opacity=.13] {path_(cam(g))}--cycle;"


SCORE_CMAP = [(178, 24, 43), (214, 96, 77), (244, 165, 130), (214, 214, 214), (146, 197, 222), (67, 147, 195), (33, 102, 172)]


def score_colour(u: float):
    x = np.linspace(0, 1, len(SCORE_CMAP))
    return tuple(np.interp(u, x, [c[i] / 255 for c in SCORE_CMAP]) for i in range(3))


def footprint(e, veh):
    L, W, fo, ro = veh
    p = np.array([[-ro, -W / 2], [L + fo, -W / 2], [L + fo, W / 2], [-ro, W / 2]])
    c, s = math.cos(e[2]), math.sin(e[2])
    return p @ np.array([[c, s], [-s, c]]) + np.asarray(e[:2])


def curve(p, n=4):
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5 * (2 * q[i] + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t ** 2
                 + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t ** 3) for i in range(1, len(q) - 2)]
    return np.vstack(out + [p[-1:]])


def translator_precision(n: int) -> np.ndarray:
    """Median error of the translators (latent -> position) as drawn, from 0 to 5 s (paper_figures.py relative_error)."""
    e = np.load(DATA_DIR / "translator_error_rel.npz")["median"].mean(0)
    return np.interp(np.linspace(0, len(e) - 1, n), np.arange(len(e)), e)


def band_edges(Q, extra=.25, width=None):
    """Mean path of several imagined paths Q (n, step, 2), its normal and half-width: 2 standard deviations between
    them, starting at zero at the command (like spread_fan() in paper_figures_topview.py)."""
    c = Q.mean(0)
    sd = np.sqrt(((Q - c) ** 2).sum(-1).mean(0))
    a = 2 * sd + extra * np.linspace(0, 1, len(c)) ** 1.5 if width is None else np.asarray(width, float)
    k = np.flatnonzero(np.r_[1.0, np.linalg.norm(np.diff(c, axis=0), axis=1)] > 2e-3)
    c, a = c[k], a[k]
    d = np.gradient(c, axis=0)
    d = np.array([d[max(0, t - 3):t + 4].mean(0) for t in range(len(d))])
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    for t in range(1, len(n)):
        if n[t] @ n[t - 1] < 0:
            n[t] = -n[t]
    return c, n, a


def imagined_figure(scenario_id: int = 580) -> None:
    d = pickle.load(open(DATA_DIR / f"imaginadas_{scenario_id}.pkl", "rb"))
    W3 = pickle.load(open(DATA_DIR / f"imaginadas3_{scenario_id}.pkl", "rb"))
    assert np.allclose(W3["S"], d["S"]) and [m["step"] for m in W3["M"]] == [m["step"] for m in d["M"]]
    S, par = d["S"], d["par"]
    v, cr = par.vehicle, par.crop
    veh = (v.L, v.width, v.front_overhang, v.rear_overhang)
    s, xg = cr.row_spacing, cr.n_lanes * cr.row_spacing
    x0, x1, y0, y1 = -cr.x_margin, xg + cr.x_margin, -3.1, cr.headland_width + cr.y_margin_top
    cam = Camera(-101, 43)
    scale = .56  # cm per metre
    step_x = 5.15 / scale
    T = [f"\\begin{{tikzpicture}}[x={scale}cm,y={scale}cm,font=\\footnotesize,>={{Stealth[length=3.2pt,width=2.6pt]}}]"]
    for k, m in enumerate(d["M"]):
        step = m["step"]
        T.append(f"\\begin{{scope}}[shift={{({k * step_x:.3f},0)}}]")
        ground = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
        T.append(f"\\fill[black!4] {path_(cam(ground))}--cycle;")
        for x in np.arange(x0, x1 + .01, 1.0):  # 1 m grid
            T.append(f"\\draw[black!16,line width=.2pt] {path_(cam([(x, y0), (x, y1)]))};")
        for y in [q for q in np.arange(math.ceil(y0), y1 + .01, 1.0)]:
            T.append(f"\\draw[black!16,line width=.2pt] {path_(cam([(x0, y), (x1, y)]))};")
        T.append(f"\\draw[black!60,line width=.4pt] {path_(cam([(x0, y0), (x0, y1), (x1, y1), (x1, y0)]))};")
        ground_start = len(T)
        meta = cam(footprint((xg, 0, -math.pi / 2), veh))
        T.append(f"\\filldraw[fill=white,draw=black,line width=.45pt,densely dashed] {path_(meta)}--cycle;")
        T.append(f"\\draw[az,line width=1.2pt,line cap=round,line join=round] {path_(cam(S[:step + 1:2, :2]))};")  # what has already been driven
        lead_axle = 0.0 if m["reverse"] else v.L  # the leading axle is drawn
        m3 = W3["M"][k]  # the three proposals imagined by the three models (paper_figures.py propuestas)
        P = m3["Q"][..., :2] + lead_axle * np.stack([np.cos(m3["Q"][..., 2]), np.sin(m3["Q"][..., 2])], -1)
        Pj = P[m3["j"]]  # the chosen command, imagined by each model; the fan shows the precision of the decoding into positions
        cc, nn, aa = band_edges(Pj, width=translator_precision(Pj.shape[1]))
        for f in np.linspace(1, .08, 12):  # up to 5 s, with a translucent edge
            B = np.vstack([cc + f * aa[:, None] * nn, (cc - f * aa[:, None] * nn)[::-1]])
            T.append(f"\\fill[lat,opacity=.07] {path_(cam(B))}--cycle;")
        q = Pj.mean(0)  # the chosen command (mean of the three models)
        T.append(f"\\draw[black!50,line width=1.0pt,line cap=round,line join=round] {path_(cam(q[::2]))};")
        # solids, from far to near
        ex = S[step, 0] + .5 * v.L * math.cos(S[step, 2])
        co, si = math.cos(S[step, 2]), math.sin(S[step, 2])
        outside = S[step, 1] + min(0, v.L * si) - .6 > 0
        box = [(S[step, 0] + co * a - si * b2, S[step, 1] + si * a + co * b2, z) for a, b2, z in
                [(p, q, z) for p in (-.3, v.L + v.front_overhang) for q in (-.6, .6) for z in (0, .8)] + [(p, q, 1.6) for p in (-.2, .65) for q in (-.35, .35)]]
        rows, shadows = [], [shadow(cam, box)]
        for i in range(math.floor(x0 / s) - 1, math.ceil(x1 / s) + 1):
            a, b = (i + .5) * s - cr.row_width / 2, (i + .5) * s + cr.row_width / 2
            if a < x0 or b > x1:
                continue
            vv = [(x, y, z) for z in (0, .85) for x, y in ((a, y0), (b, y0), (b, 0), (a, 0))]
            ff = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
            rows.append((a, solid(cam, vv, ff, (.80, .87, .78)))); shadows.append(shadow(cam, vv))
        T[ground_start:ground_start] = shadows
        # the camera looks from the left: rows to the right of the tractor go behind it; those to the left, in front
        tr = vehicle3d(cam, S[step, :3], float(S[step, 4]), veh)
        T += [q for a, q in sorted(rows, reverse=True) if not outside and a > ex] + [tr]
        T += [q for a, q in sorted(rows, reverse=True) if outside or a <= ex]
        if k == 0:
            g = cam((xg, -.85))[0]
            T.append(f"\\node[font=\\scriptsize] at ({g[0]:.3f},{g[1]:.3f}) {{goal}};")
        ground_2d = cam(ground)
        T.append(f"\\node[anchor=north] at ({(ground_2d[:, 0].min() + ground_2d[:, 0].max()) / 2:.3f},{ground_2d[:, 1].min() - .25:.3f}) "
                 f"{{({'abc'[k]}) $t={step * .1:g}\\,\\mathrm{{s}}$}};")
        T.append("\\end{scope}")
    y, xi = ground_2d[:, 1].min() - 1.85, ground_2d[:, 0].min()
    X0 = xi + 6.0
    X0 = xi + 2.5
    T.append(f"\\draw[az,line width=1.5pt,line cap=round] ({X0:.3f},{y:.3f})--+(1.1,0);\\node[leg] at ({X0 + 1.2:.3f},{y:.3f}) {{driven}};")
    X0 += 4.6
    T.append(f"\\draw[black!50,line width=1.2pt,line cap=round] ({X0:.3f},{y:.3f})--+(1.1,0);\\node[leg] at ({X0 + 1.2:.3f},{y:.3f}) {{chosen command}};")
    X0 += 7.5
    for f in np.linspace(1, .08, 12):
        T.append(f"\\fill[lat,opacity=.07] ({X0:.3f},{y:.3f})--({X0 + 1.1:.3f},{y + .32 * f:.3f})--({X0 + 1.1:.3f},{y - .32 * f:.3f})--cycle;")
    T.append(f"\\node[leg] at ({X0 + 1.2:.3f},{y:.3f}) {{precision of the decoding into positions}};")
    T.append("\\end{tikzpicture}")
    compile_tikz("imagined_figure", "\n".join(T))


# ------------------------------------------------------------------ overlaid runs
def repeated_runs(scenario_id: int = 14) -> None:
    from headland_rl.envs.params import CropParams

    scale = .56
    T = [f"\\begin{{tikzpicture}}[x={scale}cm,y={scale}cm,font=\\footnotesize,>={{Stealth[length=3.2pt,width=2.6pt]}}]"]
    n_stopped = 0
    labels = {"classical": "Classical", "fpert": "Single RL policy", "turnwm": "TurnWM"}
    for k, (system, label) in enumerate(labels.items()):
        d = np.load(DATA_DIR / f"calles_{system}_{scenario_id}.npz", allow_pickle=True)
        R, cr = list(d["R"]), CropParams(**json.loads(str(d["crop"])))
        s, xg = cr.row_spacing, cr.n_lanes * cr.row_spacing
        x0, x1, y0, lim = -cr.x_margin, xg + cr.x_margin, -2.9, cr.headland_width + cr.y_margin_top
        T.append(f"\\begin{{scope}}[shift={{({k * (x1 - x0 + 1.35):.3f},0)}}]")
        for i in range(math.floor(x0 / s) - 1, math.ceil(x1 / s) + 1):
            a, b = (i + .5) * s - cr.row_width / 2, (i + .5) * s + cr.row_width / 2
            if a < x0 - .1 or b > x1 + .1:
                continue
            T.append(f"\\fill[black!7] ({a:.3f},{y0}) rectangle ({b:.3f},0);\\fill[pattern={{Lines[angle=45,distance=2pt,line width=.25pt]}},pattern color=black!45] ({a:.3f},{y0}) rectangle ({b:.3f},0);")
            T.append(f"\\draw[line width=.4pt] ({a:.3f},{y0})--({a:.3f},0)--({b:.3f},0)--({b:.3f},{y0});")
        T.append(f"\\fill[pattern={{Lines[angle=45,distance=2pt,line width=.25pt]}},pattern color=black!45] ({x0:.3f},{lim:.3f}) rectangle ({x1:.3f},{lim + .22:.3f});")
        T.append(f"\\draw[line width=.5pt] ({x0:.3f},{lim:.3f})--({x1:.3f},{lim:.3f});")
        for r in R:  # good = turns and enters the next alley without touching
            r["good"] = bool(r["continues"] and r["continues"]["ok"])
            r["hit"] = bool(r["collision"] or (r["continues"] and not r["continues"]["ok"] and r["continues"]["reason"] != "timeout"))
        n_stopped += sum(not r["good"] and not r["hit"] for r in R)
        ordered = sorted(R, key=lambda r: (r["hit"], not r["good"]))
        def thin_path(S):
            p = S[:, :2]
            p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-4]]
            return np.vstack([p[:-1:3], p[-1:]])
        for r in ordered:  # the row follower, in grey
            for S in (r["before"], r["after"]):
                if len(S) > 3:
                    T.append(f"\\draw[black!45,line width=.22pt,opacity=.55] {path_(thin_path(S))};")
        for r in ordered:
            col = "az" if r["good"] else ("ro" if r["hit"] else "black!60")
            T.append(f"\\draw[{col},line width=.28pt,opacity=.5,line join=round] {path_(thin_path(r['S']))};")
        for r in ordered:
            q = (r["after"] if len(r["after"]) else r["S"])[-1, :2]
            if r["hit"]:
                T.append(f"\\draw[ro,line width=.6pt] ({q[0]:.3f},{q[1]:.3f}) +(-.085,-.085)--+(.085,.085) +(-.085,.085)--+(.085,-.085);")
            elif not r["good"]:
                T.append(f"\\filldraw[fill=white,draw=black,line width=.45pt] ({q[0]:.3f},{q[1]:.3f}) circle (1.1pt);")
        # direction of travel: small arrow in each alley
        T.append(f"\\draw[->,line width=.6pt] (-.42,-2.45)--(-.42,-1.75);\\draw[->,line width=.6pt] ({xg + .42:.3f},-1.75)--({xg + .42:.3f},-2.45);")
        if k == 0:
            xc = x0 + .12
            T.append(f"\\draw[<->,line width=.35pt] ({xc:.3f},0)--({xc:.3f},{cr.headland_width:.3f}) node[midway,left=-1pt] {{$H$}};")
            T.append(f"\\draw[line width=.25pt,black!50] ({xc - .2:.3f},0)--({-.5 * s - .25:.3f},0) ({xc - .2:.3f},{cr.headland_width:.3f})--({xc + .2:.3f},{cr.headland_width:.3f});")
            T.append(f"\\draw[<->,line width=.35pt] (0,{y0 - .25:.3f})--({xg:.3f},{y0 - .25:.3f}) node[midway,fill=white,inner sep=1pt] {{$d$}};")
        T.append(f"\\node[anchor=north,align=center] at ({(x0 + x1) / 2:.3f},{y0 - .55:.3f}) {{({'abc'[k]}) {label}\\\\[-1pt]${sum(r['good'] for r in R)}/{len(R)}$ completed}};")
        T.append("\\end{scope}")
    an = 3 * (x1 - x0) + 2 * 1.35
    y, X0 = y0 - 2.45, x0 + an / 2 - 7.9 - (2.2 if n_stopped else 0)
    T.append(f"\\draw[black!45,line width=.7pt] ({X0:.3f},{y:.3f})--+(.8,0);\\node[leg] at ({X0 + .85:.3f},{y:.3f}) {{row following}};")
    X0 += 5.9
    T.append(f"\\draw[az,line width=.7pt] ({X0:.3f},{y:.3f})--+(.8,0);\\node[leg] at ({X0 + .85:.3f},{y:.3f}) {{completed turn}};")
    X0 += 6.2
    T.append(f"\\draw[ro,line width=.7pt] ({X0:.3f},{y:.3f})--+(.8,0) +(.7,-.1)--+(.9,.1) +(.7,.1)--+(.9,-.1);\\node[leg] at ({X0 + .95:.3f},{y:.3f}) {{collision}};")
    if n_stopped:
        X0 += 4.4
        T.append(f"\\draw[black!60,line width=.7pt] ({X0:.3f},{y:.3f})--+(.8,0);\\filldraw[fill=white,draw=black,line width=.45pt] ({X0 + .8:.3f},{y:.3f}) circle (1.1pt);\\node[leg] at ({X0 + .95:.3f},{y:.3f}) {{stopped}};")
    T.append("\\end{tikzpicture}")
    compile_tikz("repeated_runs", "\n".join(T))


if __name__ == "__main__":
    for g in (sys.argv[1:] or ["imagined_figure", "repeated_runs"]):
        globals()[g]()
