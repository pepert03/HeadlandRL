"""All the figures of the paper's final comparison, for one exam: python figures_final.py v12|v13.
v12: world model ss10_r (runs/final36); v13: the candidate t20 (runs/final39)."""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
sys.stdout.reconfigure(encoding="utf-8")
R = Path(__file__).resolve().parents[2]
EX = sys.argv[1]
if EX == "v12":
    RZ, EXN = R / "runs/final36", "eval_set_v12"
    S = {"cl": "classical", "mppi": "mppi", "opt": "opt", "pl": "round8", "plsc": "round8_nocorr", "wm": "ss10_r", "wmsr": "nostop_ss10"}
    FP = ["fpert"] + [f"students/F_pert/seed_{k}" for k in range(1, 10)]
else:
    RZ, EXN = R / "runs/final39", "eval_set_v13"
    S = {"cl": "classical", "mppi": "mppi", "opt": "opt", "pl": "round8", "plsc": "round8_nocorr", "wm": "candidate", "wmsr": "candidate_nostop"}
    FP = [f"students/F_pert/seed_{k}" for k in range(10)]
ALL = "base sensors held_out both mj1 mj2 mj1s mjr mjb mjl mjlr".split()
REGIMES = ["id", "ood_geometry", "ood_dynamics", "ood_joint", "feasibility_edge", "nominal"]
V = ("1", "True", "true", "1.0")
b = lambda x: str(x) in V
SCENARIOS = {int(s["id"]): s for s in json.loads((R / f"data/eval/{EXN}.json").read_text(encoding="utf-8"))["scenarios"]}
def load(d):
    return {(c, int(r["id"])): r for c in ALL for r in csv.DictReader(open(RZ / d / c / f"exam_{EXN}/episodes.csv", encoding="utf-8"))}
D = {k: load(v) for k, v in S.items()}
F = [load(d) for d in FP]
ok = lambda r: b(r["success"]) and not b(r["collided"])
ch = lambda r: b(r["collided"])
fe = lambda k: bool(SCENARIOS[k[1]]["feasible"])
def ks(cs, reg=None, feas=None):
    return [k for k in D["wm"] if k[0] in cs and (reg is None or SCENARIOS[k[1]]["regime"] == reg) and (feas is None or fe(k) == feas)]
def ex(A, cs, reg=None):  # success on feasible ones
    return 100 * np.mean([ok(A[k]) for k in ks(cs, reg, True)])
def co(A, cs, reg=None, feas=None):
    return 100 * np.mean([ch(A[k]) for k in ks(cs, reg, feas)])
def e5(A, cs):
    return 100 * np.mean([ok(A[k]) and float(A[k]["segments"]) <= 5 for k in ks(cs, None, True)])
def mc(A, B, kk, f):
    a = sum(f(A[k]) and not f(B[k]) for k in kk); c = sum(f(B[k]) and not f(A[k]) for k in kk)
    return binomtest(a, a + c).pvalue if a + c else 1.0
def holm(ps):
    o, m, out = np.argsort(ps), 0.0, [0.0] * len(ps)
    for i, k in enumerate(o):
        m = max(m, min(1.0, (len(ps) - i) * ps[k])); out[k] = m
    return out
fm = lambda f, cs, reg=None: np.mean([f(x, cs, reg) for x in F])
cel = lambda A, cs, reg=None: "%.1f (%.1f)" % (ex(A, cs, reg), co(A, cs, reg))
celF = lambda cs, reg=None: "%.1f (%.1f)" % (fm(ex, cs, reg), fm(co, cs, reg))
ORDER = ["cl", "mppi", "opt", "F", "pl", "plsc", "wm", "wmsr"]
print("== eval set by regime (feasible / total)")
for g in REGIMES:
    L = [s for s in SCENARIOS.values() if s["regime"] == g]; print(" ", g, sum(s["feasible"] for s in L), "/", len(L))
print("  total", sum(s["feasible"] for s in SCENARIOS.values()), "/", len(SCENARIOS))
print("== final table")
for c in ALL:
    print(" ", c, " & ".join(celF([c]) if s == "F" else cel(D[s], [c]) for s in ORDER))
G3 = {"Kinematic": ALL[:4], "MuJoCo, field": ALL[4:7], "MuJoCo, unseen": ALL[7:]}
print("== by regime")
for g, cs in G3.items():
    for s in ORDER[:-1]:
        print(" ", g, s, " & ".join(celF(cs, r) if s == "F" else cel(D[s], cs, r) for r in REGIMES))
G6 = {"Kin": ALL[:4], "Field": ALL[4:7], "Act": ["mjr"], "Mud": ["mjb"], "Hill": ["mjl"], "Hill+": ["mjlr"]}
print("== five segments")
for g, cs in G6.items():
    print(" ", g, " & ".join("%.1f" % (fm(lambda A, c, r: e5(A, c), cs) if s == "F" else e5(D[s], cs)) for s in ORDER[:-1]))
# --- comparisons by block
BL = {"kin no noise": ["base", "held_out"], "kin noise": ["sensors", "both"], "field no noise": ["mj1", "mj2"],
      "field noise": ["mj1s"], "act": ["mjr"], "mud": ["mjb"], "hillside": ["mjl"], "slope+act": ["mjlr"]}
def compare(a, bb, f=ok, which="success"):
    ps, out = [], []
    for n, cs in BL.items():
        kk = ks(cs, None, True) if which == "success" else ks(cs)
        A, B = D[a], D[bb]
        va = 100 * np.mean([f(A[k]) for k in kk]); vb = 100 * np.mean([f(B[k]) for k in kk])
        ps.append(mc(A, B, kk, f)); out.append((n, va, vb))
    hs = holm(ps)
    print(f"== {a} - {bb} ({which})")
    for (n, va, vb), p, h in zip(out, ps, hs):
        print(f"  {n:16s} {va:5.1f} {vb:5.1f} {va - vb:+5.1f} ratio {va / max(vb, 1e-9):.2f} p={p:.2g} holm={h:.2g}")
for o in ("pl", "plsc", "mppi", "opt"):
    compare("wm", o); compare("wm", o, ch, "collisions")
compare("pl", "mppi")
compare("wm", "wmsr"); compare("wm", "wmsr", ch, "collisions")
# groups of 7 as in summary.py
GR = {"own": ALL[:4], "field no noise": ["mj1", "mj2"], "field noise": ["mj1s"], "actuators": ["mjr"], "mud": ["mjb"], "hillside": ["mjl"], "slope+act": ["mjlr"]}
for o in ("mppi", "opt"):
    for nom, f in (("success", lambda A, cs: ex(A, cs)), ("<=5", e5)):
        print(f"== wm - {o} {nom} by group:", ", ".join(f"{g} {f(D['wm'], cs) - f(D[o], cs):+.1f}" for g, cs in GR.items()))
    print(f"   crashes {o}:", ", ".join(f"{g} {co(D[o], cs):.1f}/{co(D['wm'], cs):.1f}" for g, cs in GR.items()))
print("== ranges by condition: mppi", "%.0f-%.0f" % (min(ex(D['mppi'], [c]) for c in ALL), max(ex(D['mppi'], [c]) for c in ALL)),
      "opt", "%.0f-%.0f" % (min(ex(D['opt'], [c]) for c in ALL), max(ex(D['opt'], [c]) for c in ALL)))
print("   opt - mppi by group:", ", ".join(f"{g} {ex(D['opt'], cs) - ex(D['mppi'], cs):+.1f}" for g, cs in GR.items()))
for nom, cs in (("without noise", ["base", "held_out"]), ("with noise", ["sensors", "both"])):
    kk = ks(cs, None, False)
    print(f"== infeasible kinematic {nom}: mppi {co(D['mppi'], cs, None, False):.1f} wm {co(D['wm'], cs, None, False):.1f} pl {co(D['pl'], cs, None, False):.1f} p={mc(D['mppi'], D['wm'], kk, ch):.2g}")
for o in ("mppi", "opt"):
    fal = [D[o][k] for k in ks(ALL, None, True) if not ok(D[o][k])]
    to = [r for r in fal if b(r["timeout"])]
    extra = ""
    if o == "mppi":
        extra = f" dpos median {np.median([float(r['dpos']) for r in to]):.1f} replans median {np.median([float(r['replans']) for r in to]):.0f}"
    amb = [k for k in ks(ALL, None, True) if ok(D[o][k]) and ok(D["wm"][k])]
    print(f"== {o}: failures that time out {100 * len(to) / len(fal):.0f} %{extra}; time when both complete {np.mean([float(D[o][k]['time_s']) for k in amb]):.0f} s vs {np.mean([float(D['wm'][k]['time_s']) for k in amb]):.0f} s")
print("== F_pert: means by condition", " ".join("%.0f" % fm(ex, [c]) for c in ALL), "| mean std", "%.1f" % np.mean([np.std([ex(x, [c]) for x in F], ddof=1) for c in ALL]),
      "| best seed max", "%.0f" % max(ex(x, [c]) for x in F for c in ALL))
print("== classical: advantage of pl and wm by condition", "%.0f-%.0f" % (min(min(ex(D[s], [c]) for s in ("pl", "wm")) - ex(D['cl'], [c]) for c in ALL), max(max(ex(D[s], [c]) for s in ("pl", "wm")) - ex(D['cl'], [c]) for c in ALL)))
# --- regime: OOD geometry with target <= 4 rows
subset = [k for k in ks(ALL, None, True) if SCENARIOS[k[1]]["regime"] in ("ood_geometry", "ood_joint") and SCENARIOS[k[1]]["params"]["crop"]["n_lanes"] <= 4]
print("== OOD geom <=4 rows:", len({k[1] for k in subset}), "of", len({k[1] for k in ks(ALL) if SCENARIOS[k[1]]["regime"] in ("ood_geometry", "ood_joint")}))
for g, cs in G3.items():
    kk = [k for k in subset if k[0] in cs]
    print("  ", g, " ".join(f"{s} {100 * np.mean([ok(D[s][k]) for k in kk]):.1f}" for s in ("wm", "pl", "plsc")))
# --- clean entry and times
for g, cs in G3.items():
    print("== clean entry", g, " ".join(f"{s} {100 * np.mean([b(D[s][k].get('success_row')) for k in ks(cs, None, True)]):.1f}" for s in ("wm", "pl", "plsc", "mppi", "opt")))
med = lambda s, col: [np.nanmedian([float(D[s][k][col] or 'nan') for k in ks([c])]) for c in ALL]
print("== ms per decision (medians by condition): wm", np.round(med("wm", "ms_decision")), "pl", np.round(med("pl", "ms_plan")), "plsc", np.round(med("plsc", "ms_plan")))
print("   mppi ms_plan", np.round(med("mppi", "ms_plan")), "A* s mean", "%.0f" % np.nanmean([float(D['mppi'][k]['s_astar'] or 'nan') for k in ks(ALL)]))
# --- stopping rule
print("== rule: cost in success by condition", " ".join(f"{c} {ex(D['wmsr'], [c]) - ex(D['wm'], [c]):.1f}" for c in ALL))
print("   crashes in infeasible by condition without/with:", " ".join(f"{c} {co(D['wmsr'], [c], None, False):.0f}/{co(D['wm'], [c], None, False):.0f}" for c in ALL))
print("   crashes all scenarios kinematic pl/wm:", "%.1f/%.1f" % (co(D['pl'], ALL[:4]), co(D['wm'], ALL[:4])))
# --- vineyard
cs = ALL[4:7]
for s in ("wm", "pl"):
    kk = ks(cs, None, True)
    print(f"== in the field out of 100 feasible, {s}: completes {100 * np.mean([ok(D[s][k]) for k in kk]):.1f}, unfinished {100 * np.mean([not ok(D[s][k]) and not ch(D[s][k]) for k in kk]):.1f}, crashes {100 * np.mean([ch(D[s][k]) for k in kk]):.1f}")
H = lambda s: s["params"]["crop"]["headland_width"]
for a, c in ((3, 4), (4, 5), (5, 6), (6, 99)):
    L = [s for s in SCENARIOS.values() if a <= H(s) < c]
    print(f"   feasible with H {a}-{c}: {100 * np.mean([s['feasible'] for s in L]):.0f} % of {len(L)}")
for a, c in ((3, 4), (4, 5), (5, 6), (6, 8), (8, 99)):
    kk = [k for k in ks(cs, None, True) if a <= H(SCENARIOS[k[1]]) < c]
    seg = [float(D['wm'][k]['segments']) for k in kk if ok(D['wm'][k])]
    tt = [float(D['wm'][k]['time_s']) for k in kk if ok(D['wm'][k])]
    print(f"   H {a}-{c}: wm {100 * np.mean([ok(D['wm'][k]) for k in kk]):.0f} % cl {100 * np.mean([ok(D['cl'][k]) for k in kk]):.0f} % (n={len(kk)}) mean segments {np.mean(seg):.1f} median time {np.median(tt):.0f} s")
tt = [float(D['wm'][k]['time_s']) for k in ks(cs, None, True) if ok(D['wm'][k])]
print("   wm turn time in the field: quartiles", np.round(np.percentile(tt, [25, 50, 75]), 1))
print("== surplus segments: wm", " ".join(f"{100 * np.mean([float(D['wm'][k]['segments']) > 5 for k in ks(cs, None, True) if ok(D['wm'][k])]):.0f}" for cs in G6.values()),
      "pl", " ".join(f"{100 * np.mean([float(D['pl'][k]['segments']) > 5 for k in ks(cs, None, True) if ok(D['pl'][k])]):.0f}" for cs in G6.values()))
for o in ("pl", "plsc", "opt"):
    print(f"== <=5 wm - {o}:", ", ".join(f"{g} {e5(D['wm'], cs) - e5(D[o], cs):+.1f} p={mc(D['wm'], D[o], ks(cs, None, True), lambda r: ok(r) and float(r['segments']) <= 5):.2g}" for g, cs in G6.items()))
print("== groups for summary: wm success field", " ".join("%.1f" % ex(D['wm'], [c]) for c in ALL[4:7]), "new", " ".join("%.1f" % ex(D['wm'], [c]) for c in ALL[7:]),
      "| pl field", " ".join("%.1f" % ex(D['pl'], [c]) for c in ALL[4:7]), "new", " ".join("%.1f" % ex(D['pl'], [c]) for c in ALL[7:]),
      "| plsc field", " ".join("%.1f" % ex(D['plsc'], [c]) for c in ALL[4:7]), "new", " ".join("%.1f" % ex(D['plsc'], [c]) for c in ALL[7:]))
for s in ("mppi", "opt", "cl"):
    print(f"   {s} field", " ".join("%.1f" % ex(D[s], [c]) for c in ALL[4:7]), "new", " ".join("%.1f" % ex(D[s], [c]) for c in ALL[7:]))
