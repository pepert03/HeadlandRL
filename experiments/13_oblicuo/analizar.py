import csv, os, math, numpy as np
def leer(p): return {int(r["id"]): r for r in csv.DictReader(open(p))} if os.path.exists(p) else None
def mcn(a,b):
    k,n=min(a,b),a+b
    return min(1.0,2*sum(math.comb(n,j) for j in range(k+1))/2**n) if n else 1.0
ANG=(("m30",-30),("m20",-20),("m10",-10),(None,0),("p10",10),("p20",20),("p30",30))
def ruta(n, nombre):
    return (f"runs/robustez/{nombre}/base/exam_eval_set_v2/episodes.csv" if n is None
            else f"runs/zs/oblicuo_{n}/{nombre}/base/exam_eval_set_v2_oblicuo_{n}/episodes.csv")
print("PLANIFICADOR: septima -> obl_E (posibles, mismos escenarios)")
gan = {}
for n, a in ANG:
    S, O = leer(ruta(n, "septima")), leer(ruta(n, "obl_E"))
    ids = [i for i in S if int(S[i]["feasible"])]
    s = np.array([int(S[i]["success"]) for i in ids]); o = np.array([int(O[i]["success"]) for i in ids])
    n01 = int((s & (1 - o)).sum()); n10 = int((o & (1 - s)).sum())
    gan[a] = o.mean() - s.mean()
    f = lambda D, c: np.mean([float(D[i][c]) for i in D])
    s5 = lambda D: np.mean([int(D[i]["success"]) and int(D[i]["segments"]) <= 5 for i in ids])
    print(f"{a:+3d}: {s.mean():.1%} -> {o.mean():.1%} ({o.mean()-s.mean():+.1%}) pierde {n01} gana {n10} p={mcn(n01,n10):.2g} | choques {f(S,'collided'):.1%} -> {f(O,'collided'):.1%} | <=5 tramos {s5(S):.1%} -> {s5(O):.1%} | ms {f(S,'ms_plan'):.0f} -> {f(O,'ms_plan'):.0f} | tiempo exitos {np.mean([float(S[i]['time_s']) for i in ids if int(S[i]['success'])]):.0f} -> {np.mean([float(O[i]['time_s']) for i in ids if int(O[i]['success'])]):.0f} s")
print(f"media +-20/+-30: {np.mean([gan[a] for a in (-30,-20,20,30)]):+.1%}")
print("\nPOLITICAS SOLAS (oraculos, media de semillas, exito en posibles; choques)")
for n, a in ANG:
    fila = []
    for c, sem in (("E_pert", range(10)), ("E_pert_obl", range(10)), ("E_pert_obl0", range(5))):
        v, ch = [], []
        for k in sem:
            D = leer(ruta(n, f"oraculos/{c}/seed_{k}"))
            if D is None: continue
            pos = [r for r in D.values() if int(r["feasible"])]
            v.append(np.mean([int(r["success"]) for r in pos])); ch.append(np.mean([int(r["collided"]) for r in D.values()]))
        fila.append(f"{c} {np.mean(v):.1%}±{np.std(v, ddof=1):.1%} ({np.mean(ch):.0%}) n={len(v)}" if v else f"{c} -")
    print(f"{a:+3d}: " + " | ".join(fila))
