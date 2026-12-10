"""Experimento 33: elegir la regla de parar con las trazas de un examen conducido SIN regla (README).

Con la traza de cada episodio (nota y choques imaginados en cada decision) se sabe en que decision habria parado
cualquier regla, y hasta ahi el episodio con regla es identico al grabado. Asi que, sin volver a conducir:
  - una maniobra completada en la que la regla dispara se pierde (exacto);
  - un choque en el que la regla dispara antes se da por evitado (optimista: frenando aun puede chocar).

  uv run python experiments/33_latente_parar/elegir.py --ruta runs/conjunto33/ss10t --out runs/conjunto33/regla.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments" / "21_latente"))
from regla import Regla, dispara  # noqa: E402

SIN, CON = ("mj1", "mj2"), ("mj1s",)
# rejilla de reglas (fijada en el README antes de grabar las trazas)
VETOS = [None] + [float(u) for u in range(-15, 13)]
ABORTAS = [None] + [float(u) for u in range(-45, 6)]
PERSISTE = (1, 2, 4, 6)
CHOQUES = [(0, 1)] + [(m, k) for m in (1, 2, 3) for k in (1, 2, 4)]
# lo que cuesta hoy la regla de ss10_cal en dev_set_v2: maniobras completadas que se pierden (de 1 074 y de 537)
PRESUPUESTO = {"sin": 19, "con": 8}
V = ("1", "True", "true", "1.0")


def leer(ruta: Path, examenes, conds=SIN + CON) -> list[dict]:
    """Episodios con traza de un modelo: una entrada por (examen, condicion, escenario)."""
    eps = []
    for ex in examenes:
        for c in conds:
            p = ruta / c / f"exam_{ex}" / "episodes.csv"
            if not p.exists():
                raise SystemExit(f"falta {p}")
            with open(p, newline="") as f:
                for r in csv.DictReader(f):
                    choca = r["collided"] in V
                    eps.append(dict(examen=ex, cond=c, id=int(r["id"]), posible=r["feasible"] in V, regimen=r["regime"],
                                    completa=r["success"] in V and not choca, choca=choca,
                                    nota=np.array([float(x) for x in r["tr_nota"].split(";")]),
                                    choque=np.array([int(x) for x in r["tr_choque"]])))
                    assert len(eps[-1]["nota"]) == len(eps[-1]["choque"]) == int(float(r["n_dec"])), (p, r["id"])
    return eps


def familia(aborta, persiste, choque) -> str:
    if choque and aborta is not None:
        return "las dos"
    if choque:
        return "choque imaginado"
    return "nota" if persiste == 1 else "nota persistente"


ORDEN = ("nota", "nota persistente", "choque imaginado", "las dos")


def _racha(bajo: np.ndarray, k: int, desde: int) -> np.ndarray:
    """(E,) si en algun momento hay k verdaderos seguidos que acaban en una decision >= desde. bajo: (E, T)."""
    c = np.zeros(bajo.shape[0], dtype=np.int32)
    hay = np.zeros(bajo.shape[0], dtype=bool)
    for t in range(bajo.shape[1]):
        c = np.where(bajo[:, t], c + 1, 0)
        if t >= desde:
            hay |= c >= k
    return hay


def tablas(eps: list[dict]):
    """Para cada pieza de la regla, en que episodios dispara: vetos (V, E), nota (A, E) y choque (C, E)."""
    E, T = len(eps), max(len(e["nota"]) for e in eps)
    nota = np.full((E, T), np.inf)
    ch = np.zeros((E, T), dtype=np.int32)
    for i, e in enumerate(eps):
        nota[i, :len(e["nota"])] = e["nota"]
        ch[i, :len(e["choque"])] = e["choque"]
    fv = np.stack([np.zeros(E, bool) if u is None else nota[:, 0] < u for u in VETOS])
    combos_a = [(None, 1)] + [(u, k) for u in ABORTAS[1:] for k in PERSISTE]
    fa = np.stack([np.zeros(E, bool) if u is None else _racha(nota < u, k, 1) for u, k in combos_a])
    fc = np.stack([np.zeros(E, bool) if m == 0 else _racha(ch >= m, k, 0) for m, k in CHOQUES])
    return fv, combos_a, fa, fc


def elegir(eps: list[dict], presupuesto: dict | None = None, familias=ORDEN) -> list[dict]:
    """Todas las reglas de la rejilla que caben en el presupuesto, de mejor a peor (README, 'Como se elige')."""
    pres = PRESUPUESTO if presupuesto is None else presupuesto
    f = lambda cond: np.array([cond(e) for e in eps], dtype=np.float64)
    dev = lambda e: e["examen"] == "dev_set_v2"
    m_sin = f(lambda e: dev(e) and e["cond"] in SIN and e["posible"] and e["completa"])
    m_con = f(lambda e: dev(e) and e["cond"] in CON and e["posible"] and e["completa"])
    m_imp = f(lambda e: e["choca"] and not e["posible"])
    m_pos = f(lambda e: e["choca"] and e["posible"])
    m_ok = f(lambda e: e["posible"] and e["completa"])
    fv, combos_a, fa, fc = tablas(eps)
    out = []
    for iv, u0 in enumerate(VETOS):
        for ic, (m, kc) in enumerate(CHOQUES):
            d = fa | (fv[iv] | fc[ic])[None, :]  # (A, E): la regla dispara en algun momento
            l_sin, l_con = d @ m_sin, d @ m_con
            cabe = (l_sin <= pres["sin"]) & (l_con <= pres["con"])
            ev_imp, ev_pos, perd = d @ m_imp, d @ m_pos, d @ m_ok
            for ia in np.flatnonzero(cabe):
                u, k = combos_a[ia]
                fam = familia(u, k, m)
                if fam not in familias or (u0 is None and u is None and m == 0):
                    continue
                out.append(dict(veto=u0, aborta=u, persiste=k, choque=m, choque_k=kc, familia=fam,
                                choques_imp=int(m_imp.sum() - ev_imp[ia]), choques_pos=int(m_pos.sum() - ev_pos[ia]),
                                perdidas=int(perd[ia]), perdidas_sin=int(l_sin[ia]), perdidas_con=int(l_con[ia])))
    # menos choques en imposibles; despues, menos en posibles, menos completadas perdidas y la familia mas simple
    out.sort(key=lambda r: (r["choques_imp"], r["choques_pos"], r["perdidas"], ORDEN.index(r["familia"]), r["persiste"],
                            r["choque_k"], r["choque"], -1e9 if r["veto"] is None else r["veto"],
                            -1e9 if r["aborta"] is None else r["aborta"]))
    return out


def aplica(eps: list[dict], r: dict) -> list[tuple[int, int]]:
    """La regla r sobre cada episodio, con el mismo codigo que usa el examen: (decision en que para, que hace)."""
    regla = Regla(veto=r["veto"], aborta=r["aborta"], persiste=r["persiste"], choque=r["choque"], choque_k=r["choque_k"])
    return [dispara(regla, e["nota"], e["choque"]) for e in eps]


def resumen(eps: list[dict], r: dict) -> dict:
    """Cuenta de la regla r por examen y bloque (lo que se pone en las tablas del README)."""
    par = aplica(eps, r)
    out = {}
    for ex in sorted({e["examen"] for e in eps}):
        for b, conds in (("sin", SIN), ("con", CON)):
            idx = [i for i, e in enumerate(eps) if e["examen"] == ex and e["cond"] in conds]
            pos = [i for i in idx if eps[i]["posible"]]
            imp = [i for i in idx if not eps[i]["posible"]]
            p = lambda ii, cond: 100.0 * sum(cond(i) for i in ii) / max(len(ii), 1)
            out[f"{ex}/{b}"] = dict(
                n_pos=len(pos), n_imp=len(imp),
                completa_sin_regla=p(pos, lambda i: eps[i]["completa"]),
                completa=p(pos, lambda i: eps[i]["completa"] and par[i][0] < 0),
                choca_pos_sin_regla=p(pos, lambda i: eps[i]["choca"]), choca_pos=p(pos, lambda i: eps[i]["choca"] and par[i][0] < 0),
                choca_imp_sin_regla=p(imp, lambda i: eps[i]["choca"]), choca_imp=p(imp, lambda i: eps[i]["choca"] and par[i][0] < 0),
                no_arranca_pos=p(pos, lambda i: par[i][1] == 1), no_arranca_imp=p(imp, lambda i: par[i][1] == 1),
                abandona_pos=p(pos, lambda i: par[i][1] == 2), abandona_imp=p(imp, lambda i: par[i][1] == 2))
    return out


def texto(r: dict) -> str:
    """La regla como opciones del examen (experiments/21_latente/latente.py)."""
    o = []
    if r["veto"] is not None:
        o.append(f"veto={r['veto']:g}")
    if r["aborta"] is not None:
        o.append(f"aborta={r['aborta']:g}")
        if r["persiste"] > 1:
            o.append(f"persiste={r['persiste']}")
    if r["choque"]:
        o.append(f"choque={r['choque']}")
        if r["choque_k"] > 1:
            o.append(f"choque_k={r['choque_k']}")
    return ":".join(o)


def iguales(a: str, b: str) -> None:
    """Dos examenes de los mismos escenarios acaban igual: mismo resultado, mismo tiempo y misma nota."""
    def filas(d):
        with open(RAIZ / d / "episodes.csv", newline="") as f:
            return {r["id"]: r for r in csv.DictReader(f)}
    A, B = filas(a), filas(b)
    assert set(A) == set(B) and A, (len(A), len(B))
    dif = [i for i in A if any(A[i][c] != B[i][c] for c in ("success", "collided", "timeout", "vetado", "abortado"))
           or abs(float(A[i]["time_s"]) - float(B[i]["time_s"])) > 1e-6 or abs(float(A[i]["v_min"]) - float(B[i]["v_min"])) > 1e-3]
    if dif:
        raise SystemExit(f"DISTINTOS: {len(dif)} de {len(A)} episodios ({dif[:8]}) entre {a} y {b}")
    print(f"iguales: {len(A)} episodios, {a} y {b}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ruta", default="runs/conjunto33/ss10t", help="examenes del conjunto sin regla y con traza=1")
    ap.add_argument("--examenes", default="dev_set_v2,dev_borde_v1")
    ap.add_argument("--conds", default=",".join(SIN + CON))
    ap.add_argument("--out", default="")
    ap.add_argument("--ensayo", action="store_true", help="solo comprueba que todo corre: no ensena ninguna regla")
    ap.add_argument("--iguales", nargs=2, metavar=("A", "B"), default=None,
                    help="comprueba que dos examenes (carpetas con episodes.csv) acaban igual episodio a episodio")
    args = ap.parse_args()
    if args.iguales:
        iguales(*args.iguales)
        return
    eps = leer(RAIZ / args.ruta, args.examenes.split(","), tuple(args.conds.split(",")))
    print(f"{len(eps)} episodios con traza; imposibles {sum(not e['posible'] for e in eps)}, "
          f"de ellos chocan {sum(e['choca'] and not e['posible'] for e in eps)}")
    todas = elegir(eps)
    if not todas:
        raise SystemExit("ninguna regla cabe en el presupuesto")
    if args.ensayo:
        resumen(eps, todas[0])
        print(f"ensayo: {len(todas)} reglas caben; todo corre")
        return
    print(f"{len(todas)} reglas caben en el presupuesto {PRESUPUESTO}")
    print("\n== la mejor de cada familia (choques en imposibles / en posibles / completadas perdidas)")
    for fam in ORDEN:
        r = next((x for x in todas if x["familia"] == fam), None)
        if r is not None:
            print(f"  {fam:17s} {texto(r):45s} {r['choques_imp']} / {r['choques_pos']} / {r['perdidas']}"
                  f" (dev: {r['perdidas_sin']} sin ruido, {r['perdidas_con']} con ruido)")
    mejor = todas[0]
    print("\nELEGIDA:", texto(mejor), "| familia:", mejor["familia"])
    actual = dict(veto=-6.54, aborta=-26.62, persiste=1, choque=0, choque_k=1)
    for nombre, r in (("regla de ss10_cal (experimento 31)", actual), ("regla elegida", mejor)):
        print(f"\n== {nombre}: {texto(r)}")
        for k, v in resumen(eps, r).items():
            print(f"  {k:22s} completa {v['completa']:.1f} (sin regla {v['completa_sin_regla']:.1f}) | choca pos {v['choca_pos']:.1f} "
                  f"({v['choca_pos_sin_regla']:.1f}) imp {v['choca_imp']:.1f} ({v['choca_imp_sin_regla']:.1f}) | no arranca pos "
                  f"{v['no_arranca_pos']:.1f} imp {v['no_arranca_imp']:.1f} | abandona pos {v['abandona_pos']:.1f} imp {v['abandona_imp']:.1f}")
    print("\n== cuanto se gana pagando mas o menos (descripcion): presupuesto x -> choques en imposibles de la mejor regla")
    n_imp = sum(e["choca"] and not e["posible"] for e in eps)
    for x in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        t = elegir(eps, {"sin": int(round(x * PRESUPUESTO["sin"])), "con": int(round(x * PRESUPUESTO["con"]))})
        if t:
            print(f"  x{x:g}: {t[0]['choques_imp']} de {n_imp} ({texto(t[0])})")
    print("\n== mitad y mitad (descripcion): elegida con los escenarios pares, contada en los impares")
    par, impar = [e for e in eps if e["id"] % 2 == 0], [e for e in eps if e["id"] % 2 == 1]
    escala = lambda sub: {b: int(round(PRESUPUESTO[b] * sum(e["examen"] == "dev_set_v2" and e["cond"] in c and e["posible"] for e in sub)
                                       / max(sum(e["examen"] == "dev_set_v2" and e["cond"] in c and e["posible"] for e in eps), 1)))
                          for b, c in (("sin", SIN), ("con", CON))}
    tp = elegir(par, escala(par))
    if tp:
        d = aplica(impar, tp[0])
        ci = sum(e["choca"] and not e["posible"] for e in impar)
        print(f"  {texto(tp[0])}: en los impares, choques en imposibles {sum(e['choca'] and not e['posible'] and x[0] < 0 for e, x in zip(impar, d))}"
              f" de {ci}; completadas perdidas {sum(e['completa'] and e['posible'] and x[0] >= 0 for e, x in zip(impar, d))}")
        d = aplica(impar, mejor)
        print(f"  la elegida con todo: {sum(e['choca'] and not e['posible'] and x[0] < 0 for e, x in zip(impar, d))} de {ci}")
    if args.out:
        o = RAIZ / args.out
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(json.dumps(dict(elegida=mejor, opciones=texto(mejor), presupuesto=PRESUPUESTO, n_reglas=len(todas),
                                     por_familia={f: next((x for x in todas if x["familia"] == f), None) for f in ORDEN},
                                     resumen=resumen(eps, mejor)), indent=1), encoding="utf-8")
        print("->", o)


if __name__ == "__main__":
    main()
