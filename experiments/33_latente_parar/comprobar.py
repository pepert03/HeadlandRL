"""Prueba de funcionamiento del experimento 33: una regla cualquiera, conducida de verdad (`ss10_x`), para en los
mismos episodios y en la misma decision que dice la cuenta sobre las trazas del examen sin regla (`ss10t`), y los
episodios en los que no para acaban igual. La regla de aqui no es candidata a nada: solo ejercita todas las piezas.

  uv run python experiments/33_latente_parar/comprobar.py [--raiz runs/prueba33] [--cond mj1]
"""
from __future__ import annotations

import argparse
import csv

import elegir as el

REGLA = dict(veto=-6.54, aborta=-20.0, persiste=2, choque=3, choque_k=2)  # la de lat33_prueba.txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raiz", default="runs/prueba33")
    ap.add_argument("--cond", default="mj1")
    ap.add_argument("--examen", default="dev_set_v2")
    args = ap.parse_args()
    eps = el.leer(el.RAIZ / args.raiz / "ss10t", [args.examen], (args.cond,))
    with open(el.RAIZ / args.raiz / "ss10_x" / args.cond / f"exam_{args.examen}" / "episodes.csv", newline="") as f:
        real = {int(r["id"]): r for r in csv.DictReader(f)}
    assert len(real) == len(eps)
    n = {0: 0, 1: 0, 2: 0}
    for e, (i, que) in zip(eps, el.aplica(eps, REGLA)):
        r = real[e["id"]]
        hecho = 1 if float(r["vetado"]) == 1 else (2 if float(r["abortado"]) == 1 else 0)
        assert hecho == que, (e["id"], hecho, que)
        n[que] += 1
        if que:  # la traza del examen con regla acaba en la decision en que para, y hasta ahi es la misma
            assert int(float(r["n_dec"])) == i + 1, (e["id"], r["n_dec"], i)
            nota = [float(x) for x in r["tr_nota"].split(";")]
            assert all(abs(a - b) < 0.011 for a, b in zip(nota, e["nota"][:i + 1])), e["id"]
            assert r["tr_choque"] == "".join(str(c) for c in e["choque"][:i + 1]), e["id"]
        else:
            completa = r["success"] in el.V and r["collided"] not in el.V
            assert completa == e["completa"] and (r["collided"] in el.V) == e["choca"], e["id"]
    ch = sum(int(c) for e in eps for c in e["choque"])
    print(f"comprobado: {len(eps)} episodios; sigue {n[0]}, no arranca {n[1]}, abandona {n[2]}; "
          f"choques imaginados en las trazas: {ch} en {sum(len(e['choque']) for e in eps)} decisiones")
    assert n[1] + n[2] > 0, "la regla de prueba no ha parado ningun episodio: no se ha comprobado nada"


if __name__ == "__main__":
    main()
