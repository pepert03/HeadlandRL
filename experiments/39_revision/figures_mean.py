"""Figures of the final comparison with the world model as the mean of its three ensembles (t20, t20_b, t20_c) on
eval_set_v13. Comparisons are made ensemble by ensemble (sign test by scenario, Holm over the 8 blocks) and the
number of the three in which they are significant is reported.  python figures_mean.py"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parents[2]
RZ, EXN = R / "runs/final39", "eval_set_v13"
ALL = "base sensors held_out both mj1 mj2 mj1s mjr mjb mjl mjlr".split()
REGIMES = ["id", "ood_geometry", "ood_dynamics", "ood_joint", "feasibility_edge", "nominal"]
b = lambda x: str(x) in ("1", "True", "true", "1.0")
SCENARIOS = {int(s["id"]): s for s in json.loads((R / f"data/eval/{EXN}.json").read_text(encoding="utf-8"))["scenarios"]}
load = lambda d: {(c, int(r["id"])): r for c in ALL for r in csv.DictReader(open(RZ / d / c / f"exam_{EXN}/episodes.csv", encoding="utf-8"))}
D = {k: load(v) for k, v in {"cl": "classical", "mppi": "mppi", "opt": "opt", "pl": "round8", "plsc": "round8_nocorr", "wmsr": "candidate_nostop", "ss": "ss10_r"}.items()}
W = [load(d) for d in ("candidate", "t20_b", "t20_c")]
F = [load(f"students/F_pert/seed_{k}") for k in range(10)]
ok = lambda r: b(r["success"]) and not b(r["collided"])
ch = lambda r: b(r["collided"])
o5 = lambda r: ok(r) and float(r["segments"]) <= 5
def ks(cs, reg=None, feas=None):
    return [k for k in W[0] if k[0] in cs and (reg is None or SCENARIOS[k[1]]["regime"] == reg) and (feas is None or bool(SCENARIOS[k[1]]["feasible"]) == feas)]
pc = lambda A, kk, f: 100 * np.mean([f(A[k]) for k in kk])
ex = lambda A, cs, reg=None: pc(A, ks(cs, reg, True), ok)
co = lambda A, cs, reg=None, feas=None: pc(A, ks(cs, reg, feas), ch)
e5 = lambda A, cs, reg=None: pc(A, ks(cs, reg, True), o5)
m = lambda L, f, *a: float(np.mean([f(x, *a) for x in L]))
sd = lambda L, f, *a: float(np.std([f(x, *a) for x in L], ddof=1))
def holm(ps):
    o, mm, out = np.argsort(ps), 0.0, [0.0] * len(ps)
    for i, k in enumerate(o):
        mm = max(mm, min(1.0, (len(ps) - i) * ps[k])); out[k] = mm
    return out
def mc(A, B, kk, f):
    a = sum(f(A[k]) and not f(B[k]) for k in kk); c = sum(f(B[k]) and not f(A[k]) for k in kk)
    return binomtest(a, a + c).pvalue if a + c else 1.0
BL = {"kin no noise": ["base", "held_out"], "kin noise": ["sensors", "both"], "field no noise": ["mj1", "mj2"], "field noise": ["mj1s"],
      "act": ["mjr"], "mud": ["mjb"], "hillside": ["mjl"], "slope+act": ["mjlr"]}
def compare(o, f=ok, which="success"):
    print(f"== wm - {o} ({which}): mean wm / {o} / diff / diffs by ensemble / Holm by ensemble")
    P = []
    for A in W:
        ps = [mc(A, D[o], ks(cs, None, True if which != "collisions" else None), f) for cs in BL.values()]; P.append(holm(ps))
    for j, (n, cs) in enumerate(BL.items()):
        kk = ks(cs, None, True if which != "collisions" else None)
        vw = [pc(A, kk, f) for A in W]; vo = pc(D[o], kk, f)
        sig = sum(P[i][j] < .05 for i in range(3))
        print(f"  {n:16s} {np.mean(vw):5.1f} {vo:5.1f} {np.mean(vw) - vo:+5.1f} [{', '.join(f'{x - vo:+.1f}' for x in vw)}] holm [{', '.join(f'{P[i][j]:.1g}' for i in range(3))}] sig {sig}/3 ratio {vo / max(np.mean(vw), 1e-9):.2f}")
cel = lambda L, cs, reg=None: "%.1f (%.1f)" % (m(L, ex, cs, reg), m(L, co, cs, reg))
celsd = lambda L, cs: "%.1f $\\pm$ %.1f (%.1f)" % (m(L, ex, cs), sd(L, ex, cs), m(L, co, cs))
print("== final table: F and wm with standard deviation")
for c in ALL:
    print(" ", c, "F", celsd(F, [c]), "| wm", celsd(W, [c]))
G3 = {"Kinematic": ALL[:4], "MuJoCo, field": ALL[4:7], "MuJoCo, unseen": ALL[7:]}
print("== by regime wm"); [print(" ", g, " & ".join(cel(W, cs, r) for r in REGIMES)) for g, cs in G3.items()]
G6 = {"Kin": ALL[:4], "Field": ALL[4:7], "Act": ["mjr"], "Mud": ["mjb"], "Hill": ["mjl"], "Hill+": ["mjlr"]}
print("== five segments wm", " & ".join("%.1f" % m(W, e5, cs) for cs in G6.values()))
for o in ("pl", "plsc", "mppi", "opt"):
    compare(o); compare(o, ch, "collisions")
compare("pl", o5, "<=5"); compare("plsc", o5, "<=5"); compare("opt", o5, "<=5"); compare("mppi", o5, "<=5")
GR = {"own": ALL[:4], "field no noise": ["mj1", "mj2"], "field noise": ["mj1s"], "actuators": ["mjr"], "mud": ["mjb"], "hillside": ["mjl"], "slope+act": ["mjlr"]}
for o in ("mppi", "opt"):
    print(f"== wm - {o} success by group:", ", ".join(f"{g} {m(W, ex, cs) - ex(D[o], cs):+.1f}" for g, cs in GR.items()))
    print(f"   <=5:", ", ".join(f"{g} {m(W, e5, cs) - e5(D[o], cs):+.1f}" for g, cs in GR.items()))
    print(f"   crashes {o}/wm:", ", ".join(f"{g} {co(D[o], cs):.1f}/{m(W, co, cs):.1f}" for g, cs in GR.items()))
for nom, cs in (("without noise", ["base", "held_out"]), ("with noise", ["sensors", "both"])):
    kk = ks(cs, None, False)
    print(f"== infeasible kinematic {nom}: mppi {co(D['mppi'], cs, None, False):.1f} wm {m(W, co, cs, None, False):.1f} p by ensemble {[round(mc(A, D['mppi'], kk, ch), 2) for A in W]}")
amb = [[k for k in ks(ALL, None, True) if ok(D["mppi"][k]) and ok(A[k])] for A in W]
print("== time when mppi and wm complete: mppi %.0f wm %.0f" % (np.mean([np.mean([float(D['mppi'][k]['time_s']) for k in a]) for a in amb]), np.mean([np.mean([float(A[k]['time_s']) for k in a]) for A, a in zip(W, amb)])))
print("== pl and wm vs classical by condition: %.0f-%.0f" % (min(min(ex(D['pl'], [c]), m(W, ex, [c])) - ex(D['cl'], [c]) for c in ALL), max(max(ex(D['pl'], [c]), m(W, ex, [c])) - ex(D['cl'], [c]) for c in ALL)))
print("== regime: edge wm by ensemble", {g: [round(ex(A, cs, 'feasibility_edge'), 1) for A in W] for g, cs in G3.items()}, "ss10_r", {g: round(ex(D['ss'], cs, 'feasibility_edge'), 1) for g, cs in G3.items()})
for g, cs in G3.items():
    print("   ", g, "wm-pl by regime:", " ".join(f"{r} {m(W, ex, cs, r) - ex(D['pl'], cs, r):+.1f}/{m(W, ex, cs, r) - ex(D['plsc'], cs, r):+.1f}" for r in REGIMES))
print("   crashes OOD dyn wm/pl:", {g: (round(m(W, co, cs, 'ood_dynamics'), 1), round(co(D['pl'], cs, 'ood_dynamics'), 1)) for g, cs in G3.items()})
subset = [k for k in ks(ALL, None, True) if SCENARIOS[k[1]]["regime"] in ("ood_geometry", "ood_joint") and SCENARIOS[k[1]]["params"]["crop"]["n_lanes"] <= 4]
for g, cs in G3.items():
    kk = [k for k in subset if k[0] in cs]
    print("== OOD <=4 rows", g, "wm %.1f pl %.1f plsc %.1f" % (np.mean([pc(A, kk, ok) for A in W]), pc(D['pl'], kk, ok), pc(D['plsc'], kk, ok)))
for g, cs in G3.items():
    kk = ks(cs, None, True)
    print("== clean entry", g, "wm %.1f" % np.mean([pc(A, kk, lambda r: b(r.get('success_row'))) for A in W]))
print("== ms wm by ensemble", [np.round([np.nanmedian([float(A[k]['ms_decision'] or 'nan') for k in ks([c])]) for c in ALL]) for A in W])
cs = ALL[4:7]; kk = ks(cs, None, True)
print("== vineyard field wm: completes %.1f unfinished %.1f crashes %.1f" % (np.mean([pc(A, kk, ok) for A in W]), np.mean([pc(A, kk, lambda r: not ok(r) and not ch(r)) for A in W]), np.mean([pc(A, kk, ch) for A in W])))
H = lambda s: s["params"]["crop"]["headland_width"]
for a, c in ((3, 4), (4, 5), (5, 6), (6, 8), (8, 99)):
    kh = [k for k in kk if a <= H(SCENARIOS[k[1]]) < c]
    seg = np.mean([np.mean([float(A[k]['segments']) for k in kh if ok(A[k])]) for A in W])
    tt = np.mean([np.median([float(A[k]['time_s']) for k in kh if ok(A[k])]) for A in W])
    print(f"   H {a}-{c}: wm {np.mean([pc(A, kh, ok) for A in W]):.0f} % segments {seg:.1f} median time {tt:.0f} s")
print("== surplus segments wm:", " ".join("%.0f" % np.mean([100 * np.mean([float(A[k]['segments']) > 5 for k in ks(cs, None, True) if ok(A[k])]) for A in W]) for cs in G6.values()))
print("== summary: wm field", [round(m(W, ex, [c]), 1) for c in ALL[4:7]], "new", [round(m(W, ex, [c]), 1) for c in ALL[7:]], "in-house", [round(m(W, ex, [c]), 1) for c in ALL[:4]])
print("== by ensemble and seed (for the appendix): completes (crashes) and <=5 in three groups")
for n, A in zip(("t20 (0-2)", "t20_b (3-5)", "t20_c (6-8)"), W):
    print("  ", n, " & ".join(f"{ex(A, cs):.1f} ({co(A, cs):.1f}) & {e5(A, cs):.1f}" for cs in G3.values()))
for i, A in enumerate(F):
    print("   F seed", i, " & ".join(f"{ex(A, cs):.1f} ({co(A, cs):.1f}) & {e5(A, cs):.1f}" for cs in G3.values()))
