"""Experimento 35: recalibrar el aviso de choque de la regla de parar con trazas (sin torch ni MuJoCo)."""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "experiments/35_regla_fisica_nueva"))
sys.path.insert(0, str(RAIZ / "experiments/21_latente"))

import calibrar as ca  # noqa: E402


def ep(ok, choca, choques, nota=20.0):
    return {"ok": ok, "choca": choca, "parado": 0, "n_dec": len(choques),
            "tr_nota": ";".join(f"{nota:.2f}" for _ in choques), "tr_choque": "".join(str(c) for c in choques)}


def test_intercala_y_recorta(tmp_path):
    for k, largos in enumerate([(10, 20, 30), (4, 6)]):
        with open(tmp_path / f"trazas_{k:02d}.jsonl", "w", encoding="utf-8") as f:
            for n in largos:
                f.write(json.dumps({**ep(1, 0, [0] * n), "proc": k}) + "\n")
    eps = ca.episodios(tmp_path)
    assert [(e["n_dec"], e["proc"]) for e in eps] == [(10, 0), (4, 1), (20, 0), (6, 1), (30, 0)]
    # 10 + 4 decisiones = 7 s; con 0,1 minutos (6 s) entran los dos primeros (el que cruza entra entero)
    assert [e["n_dec"] for e in ca.recortar(eps, 0.1)] == [10, 4]
    assert len(ca.recortar(eps, None)) == 5


def test_cuentas_coinciden_con_la_regla():
    eps = [ep(1, 0, [0, 2, 2, 0, 0]),  # la actual (2, 2) para aqui: se pierde una completada
           ep(1, 0, [0, 2, 0, 2, 0]),  # nunca dos seguidas
           ep(0, 1, [0, 3, 3, 3, 0]),  # choca: la actual lo evita
           ep(1, 0, [1, 1, 1, 1, 1])]  # un solo modelo
    a = ca.cuentas(eps, 2, 2)
    assert (a["para"], a["pierde"], a["evita"], a["n_ok"], a["n_choca"]) == (0.5, 1 / 3, 1, 3, 1)
    b = ca.cuentas(eps, 2, 1)
    assert (b["para"], b["pierde"], b["evita"]) == (0.75, 2 / 3, 1)
    c = ca.cuentas(eps, 3, 3)
    assert (c["para"], c["pierde"], c["evita"]) == (0.25, 0.0, 1)
    d = ca.cuentas(eps, 0, 1)  # sin aviso de choque: solo la nota, que aqui nunca baja
    assert (d["para"], d["pierde"], d["evita"]) == (0.0, 0.0, 0)
    # la nota baja tambien cuenta (aborta=-42), con cualquier aviso
    assert ca.cuentas([ep(1, 0, [0, 0, 0], nota=-50.0)], 0, 1)["pierde"] == 1.0


def test_elegir():
    tabla = [{"m": 0, "k": 1, "para": 0.0, "pierde": 0.0, "evita": 0},
             {"m": 2, "k": 2, "para": 0.30, "pierde": 0.20, "evita": 9},
             {"m": 2, "k": 4, "para": 0.10, "pierde": 0.05, "evita": 6},
             {"m": 3, "k": 4, "para": 0.08, "pierde": 0.02, "evita": 6},
             {"m": 3, "k": 8, "para": 0.02, "pierde": 0.0, "evita": 1}]
    ref = {"para": 0.10, "pierde": 0.05}
    # r1: lo que mas evita sin perder mas que en campo; empate en evitar -> la que menos pierde
    assert (ca.elegir(tabla, ref, "r1")["m"], ca.elegir(tabla, ref, "r1")["k"]) == (3, 4)
    # r2: la que mas para sin parar mas que en campo (no mira resultados)
    assert (ca.elegir(tabla, ref, "r2")["m"], ca.elegir(tabla, ref, "r2")["k"]) == (2, 4)
    # si ni la nota sola cabe, la que menos pierde / menos para
    sin = [dict(t, pierde=t["pierde"] + 0.5, para=t["para"] + 0.5) for t in tabla]
    assert ca.elegir(sin, ref, "r1")["k"] in (1, 8) and ca.elegir(sin, ref, "r1")["pierde"] == 0.5
    assert ca.elegir(sin, ref, "r2")["para"] == 0.5


def test_spec_y_rejilla():
    assert ca.spec(2, 2) == "plan=0:im=10:elige=min:veto=-12:aborta=-42:choque=2:choque_k=2"
    assert ca.spec(0, 1) == "plan=0:im=10:elige=min:veto=-12:aborta=-42"
    assert ca.ACTUAL in ca.REJILLA and (0, 1) in ca.REJILLA and len(ca.REJILLA) == 25


def test_main_escribe_la_regla(tmp_path, monkeypatch):
    for nombre, eps in (("campo", [ep(1, 0, [0, 2, 2, 0])] + [ep(1, 0, [0] * 6)] * 9),  # la actual pierde 1 de 10
                        ("f", [ep(1, 0, [2, 2, 2, 0])] * 3 + [ep(0, 1, [3, 3, 3, 3])] * 2 + [ep(1, 0, [0] * 5)] * 5)):
        (tmp_path / nombre).mkdir()
        with open(tmp_path / nombre / "trazas_00.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(e) + "\n" for e in eps)
    monkeypatch.setattr(ca, "RAIZ", tmp_path)
    monkeypatch.setattr(sys, "argv", ["calibrar.py", "--trazas", "f", "--campo", "campo", "--modo", "r1", "--out", "r.json"])
    ca.main()
    d = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    # en f la actual pierde 3 de 8; las que esperan 4 decisiones seguidas solo paran los choques
    assert d["actual"]["pierde"] == 3 / 8 and d["elegida"]["pierde"] <= 0.1 and d["elegida"]["evita"] == 2
    assert d["spec"].endswith(f"choque={d['elegida']['m']}:choque_k={d['elegida']['k']}")
