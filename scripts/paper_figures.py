"""Paper figures in the new style (samples of 16 Dec 2026). Run first: scripts/paper_figures_data.py.

  python scripts/paper_figures.py train_translator     trains latent -> pose (for drawing only) and measures its error
  python scripts/paper_figures.py imagined_figure    trajectories TurnWM imagines at three moments of a turn
  python scripts/paper_figures.py repeated_runs     many overlaid runs, per system
  -> docs/overleaf/figure_samples/*.pdf
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), str(ROOT / "experiments/21_latent")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Polygon, Rectangle

import paper_figures_data as D

DATA_DIR, OUT_DIR = D.OUT_DIR, ROOT / "docs/overleaf/figure_samples"
BLUE, ORANGE, RED, GREY, INK = "#0B5C8A", "#E08214", "#C8372D", "#8A949B", "#222222"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8,
    "mathtext.fontset": "stixsans", "pdf.fonttype": 42, "axes.linewidth": 0.6, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02})


# ------------------------------------------------------------------ shared pieces
def draw_field(ax, crop, y0=-2.4, scale=True) -> None:
    """Rows and boundaries in grey on a white background."""
    s, H = crop.row_spacing, crop.headland_width
    xg = crop.n_lanes * s
    x0, x1, yt = -crop.x_margin, xg + crop.x_margin, H + crop.y_margin_top
    for k in range(math.floor(x0 / s) - 1, math.ceil(x1 / s) + 1):
        a, b = max((k + .5) * s - crop.row_width / 2, x0), min((k + .5) * s + crop.row_width / 2, x1)
        if b > a:
            ax.add_patch(Rectangle((a, y0), b - a, -y0, fc="#C9CFD3", ec="none", zorder=1))
    ax.plot([x0, x0, x1, x1], [y0, yt, yt, y0], color=INK, lw=1.0, zorder=2, solid_joinstyle="miter")
    ax.set_xlim(x0 - .12, x1 + .12)
    ax.set_ylim(y0, yt + .12)
    ax.set_aspect("equal")
    ax.axis("off")
    if scale:
        ax.plot([x1 - 2.3, x1 - .3], [yt - .35] * 2, color=INK, lw=1.4, solid_capstyle="butt", zorder=9)
        ax.text(x1 - 1.3, yt - .5, "2 m", ha="center", va="top", fontsize=7, zorder=9)


def footprint(e, veh) -> np.ndarray:
    L, W, fo, ro = veh
    p = np.array([[-ro, -W / 2], [L + fo, -W / 2], [L + fo, W / 2], [-ro, W / 2]])
    c, s = math.cos(e[2]), math.sin(e[2])
    return p @ np.array([[c, s], [-s, c]]) + np.asarray(e[:2])


def vehicle(ax, e, veh, color=INK, lw=.9, fill="white", alpha=1.0, z=7, ls="-") -> None:
    """The footprint as a rectangle, with a line at the nose."""
    p = footprint(e, veh)
    ax.add_patch(Polygon(p, closed=True, fc=fill or "none", ec=color, lw=lw, alpha=alpha, zorder=z, ls=ls))
    L = veh[0] + veh[2] + veh[3]
    q = p[[1, 2]] + (p[[0, 3]] - p[[1, 2]]) * (.28 / L)
    ax.plot(*q.T, color=color, lw=lw, alpha=alpha, zorder=z + .1)


def panel_letter(ax, t: str, label_text: str = "") -> None:
    ax.text(0, 1.015, rf"$\bf{{{t}}}$" + (f"  {label_text}" if label_text else ""), transform=ax.transAxes, ha="left",
            va="bottom", fontsize=8.5)


# ------------------------------------------------------------------ latent -> pose translator
def load_agents():
    from tdmpc import Agent

    return [Agent.load(str(ROOT / r)) for r in D.LATENT_MODELS.split("+")]


def translator_net():
    from torch import nn

    return nn.Sequential(nn.Linear(128, 256), nn.Mish(), nn.Linear(256, 256), nn.Mish(), nn.Linear(256, 4))


POSE_SCALE = torch.tensor([5.0, 5.0, 1.0, 1.0])


def pose(m, z):
    """(x, y, heading) read by the translator from a latent."""
    p = m(z) * POSE_SCALE
    return torch.stack([p[..., 0], p[..., 1], torch.atan2(p[..., 3], p[..., 2])], -1)


SCENE_ID = 580  # the scenario drawn is not used to train the translator


def train_translator() -> None:
    """Learns to read the pose from observed latents and from latents imagined with the commands actually given
    (0 to 10 decisions), and measures the error on unseen scenarios. TurnWM is unchanged."""
    torch.set_num_threads(4)
    d = [np.load(DATA_DIR / f) for f in ("probe.npz", "probe_inside.npz")]
    d = {k: np.concatenate([q[k] for q in d]) for k in ("O", "H", "S", "A", "ep")}
    O, H, S, A, ep_ids = (torch.as_tensor(d[k]) for k in ("O", "H", "S", "A", "ep"))
    S, N = S.float(), len(ep_ids)
    segment_id = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), (ep_ids[1:] != ep_ids[:-1]).long()]), 0)
    segment_id[N - len(np.load(DATA_DIR / "probe_inside.npz")["ep"]):] += 1
    is_test = (ep_ids % 5 == 0) | (ep_ids >= 580)
    Y = torch.stack([S[:, 0], S[:, 1], S[:, 2].cos(), S[:, 2].sin()], -1) / POSE_SCALE
    is_clean = ep_ids % 2 == 0  # no noise on the commands: TurnWM driving
    networks, P = [], []
    for m, ag in enumerate(load_agents()):
        torch.manual_seed(m)
        Zs, Is, Js = [], [], []  # latent, corresponding real row, starting row
        with torch.no_grad():
            z = torch.cat([ag.encode(O[i:i + 2048], H[i:i + 2048]) for i in range(0, N, 2048)])
            j = torch.arange(N)
            for k in range(11):
                Zs.append(z); Is.append(j + k); Js.append(j)
                continues = torch.where((j + k + 1 < N) & (segment_id[(j + k + 1).clamp(max=N - 1)] == segment_id[j]))[0]
                z, j = z[continues], j[continues]
                z = ag.next_latent(z, A[j + k])
        tr = [torch.where(~is_test[i])[0] for i in Is]
        r = translator_net()
        n_it = 8000
        op = torch.optim.AdamW(r.parameters(), 1e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(op, n_it)
        for it in range(n_it):
            zb, yb = [], []
            for k in range(11):
                i = tr[k][torch.randint(len(tr[k]), (192 if k == 0 else 64,))]
                zb.append(Zs[k][i]); yb.append(Y[Is[k][i]])
            p = torch.nn.functional.smooth_l1_loss(r(torch.cat(zb)), torch.cat(yb), beta=.05)
            op.zero_grad(); p.backward(); op.step(); sch.step()
        r.eval()
        networks.append(r.state_dict())
        row = {}
        with torch.no_grad():
            for label, cond in (("TurnWM drives", is_clean), ("noisy commands", ~is_clean)):
                q = []
                for k in range(11):
                    i = torch.where(is_test[Is[k]] & cond[Is[k]])[0]
                    e = (pose(r, Zs[k][i])[:, :2] - S[Is[k][i], :2]).norm(dim=1)
                    q.append((float(e.median()), float(e.quantile(.9))))
                row[label] = q
                print(f"model {m}, {label}: median (p90) [m] at 0..10:", " ".join(f"{a:.2f}({b:.2f})" for a, b in q), flush=True)
        P.append(row)
    torch.save({"networks": networks, "error": P}, DATA_DIR / "translator.pt")


def relative_error() -> None:
    """Error of the translators as drawn: the displacement from the start (what is read k decisions ahead minus
    what is read when deciding, against what actually moved), on scenarios unseen in training and with TurnWM
    driving. Saves the median and 90th percentile per model and horizon in translator_error_rel.npz."""
    d = [np.load(DATA_DIR / f) for f in ("probe.npz", "probe_inside.npz")]
    d = {k: np.concatenate([q[k] for q in d]) for k in ("O", "H", "S", "A", "ep")}
    O, H, S, A, ep_ids = (torch.as_tensor(d[k]) for k in ("O", "H", "S", "A", "ep"))
    S, N = S.float(), len(ep_ids)
    segment_id = torch.cumsum(torch.cat([torch.zeros(1, dtype=torch.long), (ep_ids[1:] != ep_ids[:-1]).long()]), 0)
    segment_id[N - len(np.load(DATA_DIR / "probe_inside.npz")["ep"]):] += 1
    is_test, is_clean = (ep_ids % 5 == 0) | (ep_ids >= 580), ep_ids % 2 == 0
    med, p90 = np.zeros((3, 11)), np.zeros((3, 11))
    with torch.no_grad():
        for m, (ag, sd) in enumerate(zip(load_agents(), torch.load(DATA_DIR / "translator.pt")["networks"])):
            r = translator_net(); r.load_state_dict(sd); r.eval()
            z = torch.cat([ag.encode(O[i:i + 2048], H[i:i + 2048]) for i in range(0, N, 2048)])
            j = torch.arange(N)
            p0 = pose(r, z)[:, :2]
            for k in range(11):
                i = torch.where(is_test[j] & is_clean[j])[0]
                e = ((pose(r, z[i])[:, :2] - p0[j[i]]) - (S[j[i] + k, :2] - S[j[i], :2])).norm(dim=1)
                med[m, k], p90[m, k] = float(e.median()), float(e.quantile(.9))
                continues = torch.where((j + k + 1 < N) & (segment_id[(j + k + 1).clamp(max=N - 1)] == segment_id[j]))[0]
                z, j = z[continues], j[continues]
                z = ag.next_latent(z, A[j + k])
            print(f"model {m}: median (p90) [m] at 0..10 decisions:", " ".join(f"{a:.2f}({b:.2f})" for a, b in zip(med[m], p90[m])), flush=True)
    np.savez(DATA_DIR / "translator_error_rel.npz", median=med, p90=p90)


# ------------------------------------------------------------------ figure: imagined trajectories
IMAGINED_CMAP = LinearSegmentedColormap.from_list("score", ["#D5DADD", "#A9C7D8", "#5C9DBF", "#0B5C8A", "#063A5C"])


@torch.no_grad()
def imagine(ags, trs, o, h, n=161, H=10):
    """n plans imagined by the three models: TurnWM's policy plus a fixed offset of the steering, from full
    right to full left, and of the speed. Returns the mean trajectory in metres, the score of the most
    pessimistic model and how many imagine a collision. Plan 0 is the policy as is."""
    e = torch.zeros(H, n, 2)
    e[..., 1] = torch.linspace(-.9, .9, n)
    e[..., 0] = .25 * torch.cos(torch.arange(n) * 2.4)  # spreads the speed deterministically
    e[:, 0] = 0
    X, V, C = [], [], []
    for ag, tr in zip(ags, trs):
        z = ag.encode(o.view(1, -1), h.view(1, *h.shape)).repeat(n, 1)
        G, discount, alive, collision, x = torch.zeros(n), torch.ones(n), torch.ones(n, dtype=bool), torch.zeros(n, dtype=bool), []
        x.append(pose(tr, z))
        for t in range(H):
            a = (ag.act_pi(z, False)[0] + e[t]).clamp(-1, 1)
            r = ag.reward(z, a)
            G += discount * r
            z = ag.next_latent(z, a)
            ended = ag.term(z).squeeze(-1) >= 0
            collision |= alive & ended & (r < 0)
            q = pose(tr, z)
            x.append(torch.where(alive.view(-1, 1), q, x[-1]))  # once finished, it stays where it is
            alive &= ~ended
            discount = discount * ag.cfg.gamma * alive.float()
        x = torch.stack(x, 1); X.append(torch.cat([x[..., :2], x[..., 2:].cos(), x[..., 2:].sin()], -1)); V.append(G + discount * ag.value(z, ag.act_pi(z, False)[0])); C.append(collision)
    return torch.stack(X).mean(0).numpy(), torch.stack(V).min(0).values.numpy(), torch.stack(C).sum(0).numpy()


@torch.no_grad()
def imagine_proposals(ags, trs, o, h, H=10):
    """What the controller actually compares: the command each model proposes with its policy, imagined by each
    of the three models (the proposed command and then its own policy, as in imagined_value). Returns
    X (proposal, model, H + 1, 4) in metres, the score of each proposal (that of the most pessimistic model) and the chosen one."""
    zs = [ag.encode(o.view(1, -1), h.view(1, *h.shape)) for ag in ags]
    candidates = torch.cat([ag.act_pi(z, False)[0] for ag, z in zip(ags, zs)])
    X = torch.zeros(len(candidates), len(ags), H + 1, 4)
    for i, (ag, tr, z0) in enumerate(zip(ags, trs, zs)):
        z, a, alive = z0.repeat(len(candidates), 1), candidates.clone(), torch.ones(len(candidates), dtype=bool)
        x = [pose(tr, z)]
        for t in range(H):
            z = ag.next_latent(z, a)
            q = pose(tr, z)
            x.append(torch.where(alive.view(-1, 1), q, x[-1]))  # once finished, it stays where it is
            alive &= ag.term(z).squeeze(-1) < 0
            a = ag.act_pi(z, False)[0]
        x = torch.stack(x, 1)
        X[:, i] = torch.cat([x[..., :2], x[..., 2:].cos(), x[..., 2:].sin()], -1)
    V = torch.stack([ag.imagined_value(z.repeat(len(candidates), 1), candidates, H) for ag, z in zip(ags, zs)]).min(0).values
    return X.numpy(), V.numpy(), int(V.argmax())


def compute_proposals(scenario_id=SCENE_ID) -> None:
    """Figure 1 (c): at the same three moments as imaginadas_<ident>.pkl, the three proposals imagined by the three
    models, already converted to vehicle paths (fit_vehicle_path). Saves imaginadas3_<ident>.pkl."""
    import pickle

    ags, trs = load_agents(), []
    for sd in torch.load(DATA_DIR / "translator.pt")["networks"]:
        r = translator_net(); r.load_state_dict(sd); r.eval(); trs.append(r)
    S, decisions, par, info = drive_scenario(scenario_id)
    changes = [i for i in range(1, len(decisions)) if decisions[i][3] != decisions[i - 1][3]]
    M = []
    for i in (2, changes[0] + 1, changes[-1] + 1):
        step, o, h, g = decisions[i]
        X, V, j = imagine_proposals(ags, trs, torch.as_tensor(o), torch.as_tensor(h))
        n_p, n_m = X.shape[:2]
        with torch.enable_grad():
            Q, e = fit_vehicle_path(X.reshape(n_p * n_m, *X.shape[2:]), S[step], par.vehicle.L, par.vehicle.delta_max, g < 0)
        Q = Q.reshape(n_p, n_m, *Q.shape[1:])
        print(f"t={step * .1:.1f} s: chosen {j}, scores {np.round(V, 1)}; path fit {np.median(e):.2f} m; "
              f"spread between models at 5 s {np.round([np.ptp(Q[k, :, -1, :2], 0).max() for k in range(n_p)], 2)} m")
        M.append({"step": step, "Q": Q, "V": V, "j": j, "reverse": g < 0})
    pickle.dump({"S": S, "par": par, "M": M, "ok": info["success"]}, open(DATA_DIR / f"imaginadas3_{scenario_id}.pkl", "wb"))


def fit_vehicle_path(X, S0, L, dmax, reverse, it=1500):
    """What the translator reads jitters by a few centimetres from one instant to the next. To draw it, for each
    plan we look for the path a vehicle with that wheelbase can follow (bicycle model, steering and speed that
    change gradually) that passes closest to the points read. Returns the path and how far it deviates."""
    X = torch.as_tensor(X, dtype=torch.float32)
    P = X[..., :2] - X[:, :1, :2] + torch.tensor(S0[:2], dtype=torch.float32)
    n, substeps, knots = len(P), 5, 5
    T = (P.shape[1] - 1) * substeps
    w = torch.zeros(n, knots, 2)
    w[..., 0] = (-.4 if reverse else .5)
    w.requires_grad_(True)
    op = torch.optim.Adam([w], 3e-2)
    u = torch.linspace(0, knots - 1, T); i = u.long().clamp(max=knots - 2); f = (u - i).view(1, -1, 1)
    f = f * f * (3 - 2 * f)
    for k in range(it):
        c = w[:, i] * (1 - f) + w[:, i + 1] * f
        v, kap = c[..., 0] * .5 / substeps, torch.tan(dmax * torch.tanh(c[..., 1])) / L
        th = float(S0[2]) + torch.cumsum(v * kap, 1)
        q = torch.stack([torch.cumsum(v * th.cos(), 1), torch.cumsum(v * th.sin(), 1)], -1) + torch.tensor(S0[:2], dtype=torch.float32)
        e = (q[:, substeps - 1::substeps] - P[:, 1:]).norm(dim=-1)
        loss = (e ** 2).mean() + 2e-3 * (w[:, 1:] - w[:, :-1]).pow(2).mean()
        op.zero_grad(); loss.backward(); op.step()
    q = torch.cat([torch.tensor(S0[:3], dtype=torch.float32).expand(n, 1, 3), torch.cat([q, th[..., None]], -1)], 1)
    return q.detach().numpy(), e.detach().numpy()


def drive_scenario(scenario_id: int, inside: float = 2.0):
    env, pol = D.prepare("turnwm")
    s = next(s for s in D.load_scenarios() if s["id"] == scenario_id)
    b = env.unwrapped
    start = [.3 * s["start"][0], -inside, np.pi / 2]  # the whole vehicle inside the alley
    obs, _ = env.reset(seed=scenario_id, options={"params": D.episode_params(s), "start": start, "mirror": False})
    S, decisions, ended = [b._state.copy()], [], False
    while not ended:
        new_item = b._steps % pol.agent.cfg.action_repeat == 0
        o = np.array(obs, np.float32)
        a = pol(obs)
        if new_item:
            decisions.append((b._steps, o, pol._hist.copy(), b._gear))
        obs, _, te, tr, info = env.step(a)
        ended = te or tr
        S.append(b._state.copy())
    if info["success"]:  # and afterwards, a row follower drives it into the alley
        measure = b._measure
        b._measure = lambda: (measure(), S.append(b._state.copy()))[0]
        print("enters the alley:", b.continue_into_lane(2.0))
        del b._measure
    return np.array(S), decisions, D.episode_params(s), info


def curve(p: np.ndarray, n=6) -> np.ndarray:
    """Smooths for drawing (Catmull-Rom through all points)."""
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5 * (2 * q[i] + (q[i + 1] - q[i - 1]) * t + (2 * q[i - 1] - 5 * q[i] + 4 * q[i + 1] - q[i + 2]) * t ** 2
                 + (3 * q[i] - q[i - 1] - 3 * q[i + 1] + q[i + 2]) * t ** 3) for i in range(1, len(q) - 2)]
    return np.vstack(out + [p[-1:]])


BLENDER = r"C:/Program Files/Blender Foundation/Blender 3.6/blender.exe"
RENDER_DIR = DATA_DIR / "render"
# red = low score (imagined collisions), blue = high score; tones that contrast with the light grey ground
SCORE_CMAP = LinearSegmentedColormap.from_list("score", ["#B3202A", "#E2603F", "#F3B15F", "#EFE3B0", "#8FC3DB", "#3B86BD", "#123F8C"])


def render_blender(name: str, E: dict, samples: int = 96) -> Path:
    import subprocess

    RENDER_DIR.mkdir(parents=True, exist_ok=True)
    j, s = RENDER_DIR / f"{name}.json", RENDER_DIR / f"{name}.png"
    j.write_text(json.dumps(E), encoding="utf-8")
    s.unlink(missing_ok=True)
    r = subprocess.run([BLENDER, "-b", "-P", str(ROOT / "scripts/paper_figures_render.py"), "--", str(j), str(s),
                        str(samples)], capture_output=True, text=True, errors="replace")
    if not s.exists():
        raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
    return s


def compute_imagined(scenario_id=SCENE_ID) -> None:
    """Drives the scenario and imagines at three moments; saves it so it can be drawn without recomputing."""
    import pickle

    ags, trs = load_agents(), []
    for sd in torch.load(DATA_DIR / "translator.pt")["networks"]:
        r = translator_net(); r.load_state_dict(sd); r.eval(); trs.append(r)
    S, decisions, par, info = drive_scenario(scenario_id)
    changes = [i for i in range(1, len(decisions)) if decisions[i][3] != decisions[i - 1][3]]
    M = []
    for i in (2, changes[0] + 1, changes[-1] + 1):
        step, o, h, g = decisions[i]
        X, V, C = imagine(ags, trs, torch.as_tensor(o), torch.as_tensor(h))
        with torch.enable_grad():
            Q, e = fit_vehicle_path(X, S[step], par.vehicle.L, par.vehicle.delta_max, g < 0)
        real = S[step:step + 51]
        ended = np.linalg.norm(Q[0, -1, :2] - real[-1, :2])
        print(f"t={step * .1:.1f} s: the fitted path deviates from the readings by {np.median(e):.2f} m (p95 {np.quantile(e, .95):.2f}); "
              f"own plan vs what was driven at 5 s: {ended:.2f} m; imagined collision in {int((C >= 2).sum())} of {len(C)}")
        M.append({"step": step, "X": X, "Q": Q, "V": V, "C": C, "reverse": g < 0})
    pickle.dump({"S": S, "par": par, "M": M, "ok": info["success"]}, open(DATA_DIR / f"imaginadas_{scenario_id}.pkl", "wb"))


def imagined_figure(scenario_id=SCENE_ID, samples=96, scale=1.0) -> None:
    import pickle

    if not (DATA_DIR / f"imaginadas_{scenario_id}.pkl").exists():
        compute_imagined(scenario_id)
    d = pickle.load(open(DATA_DIR / f"imaginadas_{scenario_id}.pkl", "rb"))
    S, par = d["S"], d["par"]
    v, c = par.vehicle, par.crop
    veh = [v.L, v.width, v.front_overhang, v.rear_overhang]
    xg = c.n_lanes * c.row_spacing
    ims = []
    for l, m in zip("abc", d["M"]):
        step, X, V, C = m["step"], m["X"], m["V"], m["C"]
        lo, hi = np.percentile(V, [4, 97])
        u = np.where(C >= 2, 0.0, np.clip((V - lo) / (hi - lo), 0, 1))
        L = []
        # point drawn: the leading axle in that segment (the front one, or the rear one when reversing)
        lead_axle = 0.0 if m["reverse"] else v.L
        heading = np.arctan2(X[..., 3], X[..., 2])
        heading_offset = (S[step, 2] - heading[:, :1] + np.pi) % (2 * np.pi) - np.pi  # the reading error at the current instant is subtracted
        heading = heading + heading_offset
        X = X[..., :2] - X[:, :1, :2] + S[step, :2]
        X = X + lead_axle * np.stack([np.cos(heading), np.sin(heading)], -1)
        X[:, 1:-1] = .25 * X[:, :-2] + .5 * X[:, 1:-1] + .25 * X[:, 2:]
        real = S[step:step + 51]
        real = real[:, :2] + lead_axle * np.stack([np.cos(real[:, 2]), np.sin(real[:, 2])], -1)
        for k, j in enumerate(np.argsort(u)):  # the best ones on top
            L.append({"p": curve(X[j], 4).tolist(), "c": matplotlib.colors.to_hex(SCORE_CMAP(round(u[j] * 24) / 24)), "g": .016,
                      "z": .02 + .05 * k / len(u)})
        L.append({"p": S[:step + 1, :2].tolist(), "c": "#7B8389", "g": .05, "z": .02})
        L.append({"p": curve(X[0]).tolist(), "c": "#0A1F5C", "g": .07, "z": .12})
        dr = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(real, axis=0), axis=1))])
        dots = [[float(np.interp(q, dr, real[:, 0])), float(np.interp(q, dr, real[:, 1]))] for q in np.arange(.22, dr[-1], .22)]
        E = {"crop": vars(c), "set_camera": "oblicua", "vehicles": [{"pose": S[step, :3].tolist(), "delta": float(S[step, 4]), "veh": veh}],
             "lines": L, "dots": dots, "meta": footprint((xg, 0, -math.pi / 2), veh).tolist(), "y0": -3.0,
             "target": [xg / 2, 1.9, 0], "az": -101, "el": 50, "dist": 27, "lente": 84,
             "res": [int(1100 * scale), int(1150 * scale)]}
        ims.append(render_blender(f"imaginadas_{l}", E, samples))
    compose_imagined(ims, [m["step"] * .1 for m in d["M"]])


LATENT_COLOUR, PROPOSAL_COLOUR = "#7A5BB0", "#8A949B"


def band_edges(Q, extra=.25):
    """Mean path of several imagined paths Q (n, step, 2), its normal and half-width: 2 standard deviations between
    them, starting at zero at the command (like spread_fan() in paper_figures_topview.py)."""
    c = Q.mean(0)
    sd = np.sqrt(((Q - c) ** 2).sum(-1).mean(0))
    a = 2 * sd + extra * np.linspace(0, 1, len(c)) ** 1.5
    k = np.flatnonzero(np.r_[1.0, np.linalg.norm(np.diff(c, axis=0), axis=1)] > 2e-3)
    c, a = c[k], a[k]
    d = np.gradient(c, axis=0)
    d = np.array([d[max(0, t - 3):t + 4].mean(0) for t in range(len(d))])
    n = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    for t in range(1, len(n)):
        if n[t] @ n[t - 1] < 0:
            n[t] = -n[t]
    return c, n, a


def imagined3_figure(scenario_id=SCENE_ID, samples=96, scale=1.0) -> None:
    """Figure 6 with what the controller actually compares: at three moments, the three proposals (mean of the three
    models, in grey; the chosen one, in blue) and a translucent fan showing how far the models diverge, up to 5 s."""
    import pickle

    d = pickle.load(open(DATA_DIR / f"imaginadas3_{scenario_id}.pkl", "rb"))
    S, par = d["S"], d["par"]
    v, c = par.vehicle, par.crop
    veh = [v.L, v.width, v.front_overhang, v.rear_overhang]
    xg = c.n_lanes * c.row_spacing
    ims = []
    for l, m in zip("abc", d["M"]):
        step, Q = m["step"], m["Q"]  # (proposal, model, step, 3), already in world frame
        lead_axle = 0.0 if m["reverse"] else v.L  # the leading axle
        P = Q[..., :2] + lead_axle * np.stack([np.cos(Q[..., 2]), np.sin(Q[..., 2])], -1)
        L = [{"p": S[:step + 1, :2].tolist(), "c": "#7B8389", "g": .05, "z": .02}]
        for k in np.argsort([k == m["j"] for k in range(len(P))]):  # the chosen one on top
            L.append({"p": P[k].mean(0).tolist(), "c": "#0A1F5C" if k == m["j"] else PROPOSAL_COLOUR, "g": .07 if k == m["j"] else .035,
                      "z": .12 if k == m["j"] else .08})
        cc, n, a = band_edges(P.reshape(-1, *P.shape[2:]))
        A = [{"L": (cc + f * a[:, None] * n).tolist(), "R": (cc - f * a[:, None] * n).tolist(), "c": LATENT_COLOUR, "a": .09, "z": .03 + .002 * i}
             for i, f in enumerate(np.linspace(1, .08, 12))]
        E = {"crop": vars(c), "set_camera": "oblicua", "vehicles": [{"pose": S[step, :3].tolist(), "delta": float(S[step, 4]), "veh": veh}],
             "lines": L, "fans": A, "meta": footprint((xg, 0, -math.pi / 2), veh).tolist(), "y0": -3.0,
             "target": [xg / 2, 1.9, 0], "az": -101, "el": 50, "dist": 27, "lente": 84,
             "res": [int(1100 * scale), int(1150 * scale)]}
        ims.append(render_blender(f"imaginadas3_{l}", E, samples))
    compose_imagined(ims, [m["step"] * .1 for m in d["M"]], new_style=True)


def compose_imagined(ims, t, new_style=False) -> None:
    from PIL import Image

    I = [np.asarray(Image.open(p)) for p in ims]
    y = np.where(np.any([i[..., 3].max(1) > 8 for i in I], axis=0))[0]
    x = np.where(np.any([i[..., 3].max(0) > 8 for i in I], axis=0))[0]
    I = [i[y[0]:y[-1] + 1, x[0]:x[-1] + 1] for i in I]
    fig_w, foot_h, head_h = 6.0, .42, .17
    img_h = fig_w / 3 * .97 * I[0].shape[0] / I[0].shape[1]
    T = img_h + foot_h + head_h
    fig = plt.figure(figsize=(fig_w, T))
    for k, i in enumerate(I):
        ax = fig.add_axes([k / 3 + .005, foot_h / T, .97 / 3, img_h / T])
        ax.imshow(i, interpolation="lanczos"); ax.axis("off")
        fig.text(k / 3 + .008, 1 - .02 / T, rf"$\bf{{{'abc'[k]}}}$  {t[k]:.0f} s", va="top", fontsize=8.5)
    if new_style:
        from matplotlib.patches import Polygon

        legend_ax = fig.add_axes([0, 0, 1, .40 / T]); legend_ax.set_xlim(0, fig_w); legend_ax.set_ylim(0, .40); legend_ax.axis("off")
        y = .197
        legend_ax.plot([.55, .80], [y] * 2, color=PROPOSAL_COLOUR, lw=1.2, solid_capstyle="round")
        legend_ax.text(.87, y, "proposed command", va="center", fontsize=7.5)
        legend_ax.plot([2.05, 2.30], [y] * 2, color="#0A1F5C", lw=2.6, solid_capstyle="round")
        legend_ax.text(2.37, y, "chosen command", va="center", fontsize=7.5)
        for f in np.linspace(1, .08, 12):
            legend_ax.add_patch(Polygon([[3.55, y], [3.85, y + .07 * f], [3.85, y - .07 * f]], closed=True, fc=LATENT_COLOUR, ec="none", alpha=.09))
        legend_ax.text(3.92, y, "spread of the three models", va="center", fontsize=7.5)
        fig.savefig(OUT_DIR / "imagined_figure.pdf", dpi=400)
        fig.savefig(OUT_DIR / "imagined_figure.png", dpi=300)
        return
    cax = fig.add_axes([.075, .17 / T, .17, .055 / T])
    cax.imshow(np.linspace(0, 1, 256)[None], aspect="auto", cmap=SCORE_CMAP); cax.axis("off")
    cax.text(-.04, .5, "low", transform=cax.transAxes, ha="right", va="center", fontsize=7.5)
    cax.text(1.04, .5, "high imagined return", transform=cax.transAxes, ha="left", va="center", fontsize=7.5)
    legend_ax = fig.add_axes([0, 0, 1, .40 / T]); legend_ax.set_xlim(0, fig_w); legend_ax.set_ylim(0, .40); legend_ax.axis("off")
    legend_ax.plot([3.02, 3.27], [.197] * 2, color="#0A1F5C", lw=2.6, solid_capstyle="round")
    legend_ax.text(3.34, .197, "own policy, imagined", va="center", fontsize=7.5)
    legend_ax.plot([4.69, 4.79, 4.89], [.197] * 3, "o", mfc="white", mec="#7B8389", mew=.6, ms=3.2)
    legend_ax.text(4.99, .197, "driven afterwards", va="center", fontsize=7.5)
    fig.savefig(OUT_DIR / "imagined_figure.pdf", dpi=400)
    fig.savefig(OUT_DIR / "imagined_figure.png", dpi=300)


# ------------------------------------------------------------------ figure: overlaid runs
NAMES = {"classical": ("Classical planner", "#7A6FB0"), "fpert": ("Single RL policy", "#2A9D8F"), "turnwm": ("TurnWM", "#1F5FBF")}


def repeated_runs(scenario_id=14, systems=("classical", "fpert", "turnwm"), samples=128) -> None:
    """A small frameless row: rows and vehicle rendered from above and, on top, the paths as vectors."""
    from PIL import Image

    from headland_rl.envs.params import CropParams

    D_ = {s: np.load(DATA_DIR / f"repetidas_{s}_{scenario_id}.npz", allow_pickle=True) for s in systems}
    crop = CropParams(**json.loads(str(D_[systems[0]]["crop"])))
    xg, lim = crop.n_lanes * crop.row_spacing, crop.headland_width + crop.y_margin_top
    x0, x1, y0, y1 = -crop.x_margin - .1, xg + crop.x_margin + .1, -2.7, lim + .45
    veh = [1.69, 1.23, .315, .315]
    E = {"crop": vars(crop), "set_camera": "top_view", "y0": y0, "frame": [x0, x1, y0, y1], "lines": [], "alto": .8,
         "vehicles": [{"pose": [0, 0, math.pi / 2], "delta": 0.0, "veh": veh}],
         "res": [int(170 * (x1 - x0)), int(170 * (y1 - y0))], "sun_dir": [20, -22, 0], "row_colour": "#8FAA99", "sol": 1.15, "ambient": .80}
    im = np.asarray(Image.open(render_blender(f"cenital_{scenario_id}", E, samples))).astype(float) / 255
    yy = np.linspace(y1, y0, im.shape[0])[:, None]
    al_ = im[..., 3]
    im[..., 3] = np.where(al_ > .97, al_, np.clip((al_ - .20) / .80, 0, 1) * .75)  # without the ground haze: shadows only
    xx = np.linspace(x0, x1, im.shape[1])[None]
    im[..., 3] *= np.clip(np.minimum(xx - x0, x1 - xx) / .25, 0, 1)
    im[..., 3] *= np.clip((yy - y0) / 1.5, 0, 1) ** 1.2  # the rows fade out downwards
    fig_w, gap, head_h, foot_h = 5.0, .12, .42, .20
    w = (fig_w - 2 * gap) / 3
    img_h = w * (y1 - y0) / (x1 - x0)
    T = img_h + head_h + foot_h
    fig = plt.figure(figsize=(fig_w, T))
    for c, s in enumerate(systems):
        ax = fig.add_axes([c * (w + gap) / fig_w, foot_h / T, w / fig_w, img_h / T])
        ax.axis("off"); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        ax.imshow(im, extent=(x0, x1, y0, y1), zorder=1, interpolation="lanczos", aspect="auto")
        label, col = NAMES[s]
        rgb, R = matplotlib.colors.to_rgb(col), list(D_[s]["R"])
        xs = np.linspace(x0 + .1, x1 - .1, 120)  # headland boundary
        a = np.clip(np.minimum(xs - xs[0], xs[-1] - xs) / 1.6, 0, 1)
        ax.add_collection(LineCollection(np.stack([np.c_[xs[:-1], np.full(119, lim)], np.c_[xs[1:], np.full(119, lim)]], 1),
                                         colors=[tuple(1 - q * (1 - np.array([.62, .66, .69]))) for q in a[1:]], linewidths=.8, zorder=2))
        if c == 0:
            ax.text(x0 + 1.0, lim + .12, "field edge", fontsize=6.5, color="#8A949B", va="bottom")
        for r in R:
            p = r["S"][:, :2]
            g = np.concatenate([[True], np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-4])
            p = p[g][::2] if g.sum() > 20 else p
            ax.plot(*p.T, color=col, lw=3.2, alpha=.028, zorder=3, solid_capstyle="round", solid_joinstyle="round")
            light, m = np.array(rgb) * .5 + .5, 14  # from light (start) to full colour (arrival), in 14 stretches
            for k, tr in enumerate(np.array_split(np.arange(len(p) - 1), m)):
                q = k / (m - 1)
                ax.plot(*p[tr[0]:tr[-1] + 2].T, color=light * (1 - q) + np.array(rgb) * q, lw=.65, alpha=.42 + .25 * q,
                        zorder=4 + q, solid_capstyle="butt", solid_joinstyle="round")
        for r in R:
            q = r["S"][-1, :2]
            if r["collision"]:
                ax.plot(*q, "o", color="#D7263D", ms=3.3, mec="white", mew=.5, zorder=8)
            elif not r["ok"]:
                ax.plot(*q, "o", mfc="white", mec="#555C61", ms=3.0, mew=.8, zorder=7)
        n = sum(r["ok"] for r in R)
        cx = (c * (w + gap) + w / 2) / fig_w
        fig.text(cx, 1 - .02 / T, label, ha="center", va="top", fontsize=8, color="#3A4045")
        fig.text(cx, 1 - .17 / T, f"{n}", ha="right", va="top", fontsize=15, color=col, fontweight="bold")
        fig.text(cx, 1 - .245 / T, f" of {len(R)}", ha="left", va="top", fontsize=8.5, color="#7B8389")
    legend_ax = fig.add_axes([0, 0, 1, foot_h / T]); legend_ax.set_xlim(0, fig_w); legend_ax.set_ylim(0, foot_h); legend_ax.axis("off")
    legend_ax.plot([1.62], [.09], "o", color="#D7263D", ms=3.6, mec="white", mew=.4)
    legend_ax.text(1.70, .085, "collision", va="center", fontsize=7.5, color="#3A4045")
    legend_ax.plot([2.42], [.09], "o", mfc="white", mec="#555C61", ms=3.2, mew=.8)
    legend_ax.text(2.50, .085, "stopped or out of time", va="center", fontsize=7.5, color="#3A4045")
    fig.savefig(OUT_DIR / "repeated_runs.pdf", dpi=400)
    fig.savefig(OUT_DIR / "repeated_runs.png", dpi=400)


if __name__ == "__main__":
    {"train_translator": train_translator, "calcular": compute_imagined, "propuestas": compute_proposals, "imagined_figure": imagined_figure, "imagined3_figure": imagined3_figure, "relative_error": relative_error, "repeated_runs": repeated_runs}[sys.argv[1]](*[int(x) for x in sys.argv[2:3]])
