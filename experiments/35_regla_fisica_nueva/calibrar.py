"""Experimento 35: recalibrar el aviso de choque de la regla de parar en una fisica nueva (README).

Con las trazas de unos minutos de conduccion SIN regla en la fisica nueva (escenarios de la biblioteca, grabadas
con experiments/34_latente_fisica_nueva/registrar.py y `traza=1`) se sabe en que decision habria parado cualquier
regla (regla.dispara). Se elige cuantos modelos tienen que imaginar un choque (m) y durante cuantas decisiones
seguidas (k); la nota (veto=-12, aborta=-42) no se toca.

  r1 (con resultados): la que mas choques habria evitado sin perder mas maniobras completadas, en proporcion,
     de las que pierde la regla del experimento 33 en campo.
  r2 (sin resultados): la que mas veces habria parado sin parar mas, en proporcion de episodios, que la regla
     del experimento 33 en campo. No usa como acabo ningun episodio.

  uv run python experiments/35_regla_fisica_nueva/calibrar.py --trazas runs/latente35/trazas/mjl \
      --campo runs/latente35/trazas/campo --minutos 30 --modo r1 --out runs/latente35/reglas/r1_30_mjl.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "experiments" / "21_latente"))
from regla import Regla, dispara  # noqa: E402

DT_DEC = 0.5
VETO, ABORTA = -12.0, -42.0
ACTUAL = (2, 2)  # la del experimento 33
REJILLA = [(0, 1)] + [(m, k) for m in (1, 2, 3) for k in range(1, 9)]  # (0, 1) = sin aviso de choque
BASE = "plan=0:im=10:elige=min"


def episodios(carpeta: Path) -> list[dict]:
    """Episodios de todas las trazas, intercalados: el primero de cada proceso, luego el segundo..., como si los
    procesos fueran un solo vehiculo conduciendo por orden."""
    por = []
    for f in sorted(Path(carpeta).glob("trazas_*.jsonl")):
        with open(f, encoding="utf-8") as h:
            por.append([json.loads(x) for x in h if x.strip()])
    assert por, f"no hay trazas en {carpeta}"
    out = []
    for i in range(max(len(p) for p in por)):
        out += [p[i] for p in por if i < len(p)]
    return out


def recortar(eps: list[dict], minutos: float | None) -> list[dict]:
    """Los primeros episodios hasta llegar a `minutos` de conduccion (el que cruza el limite entra entero)."""
    if minutos is None:
        return eps
    out, s = [], 0.0
    for e in eps:
        if s >= minutos * 60.0:
            break
        out.append(e)
        s += e["n_dec"] * DT_DEC
    return out


def regla(m: int, k: int) -> Regla:
    return Regla(veto=VETO, aborta=ABORTA, choque=m, choque_k=k)


def spec(m: int, k: int) -> str:
    s = f"{BASE}:veto={VETO:g}:aborta={ABORTA:g}"
    return s + (f":choque={m}:choque_k={k}" if m > 0 else "")


def cuentas(eps: list[dict], m: int, k: int) -> dict:
    """Lo que habria hecho la regla (m, k) en estos episodios, conducidos sin regla."""
    r = regla(m, k)
    para = pierde = evita = 0
    for e in eps:
        notas = [float(x) for x in e["tr_nota"].split(";")] if e["tr_nota"] else []
        choques = [int(c) for c in e["tr_choque"]]
        i, _ = dispara(r, notas, choques)
        if i >= 0:
            para += 1
            pierde += int(e["ok"])
            evita += int(e["choca"])  # optimista, como en el experimento 33: frenando aun puede chocar
    n_ok, n_ch = sum(e["ok"] for e in eps), sum(e["choca"] for e in eps)
    return {"m": m, "k": k, "para": para / len(eps), "pierde": pierde / max(n_ok, 1), "evita": evita,
            "n": len(eps), "n_ok": n_ok, "n_choca": n_ch}


def elegir(tabla: list[dict], ref: dict, modo: str) -> dict:
    """r1: la que mas choques evita con `pierde` <= el de la referencia; empate, la que menos pierde y luego la
    que mas para. r2 no mira como acaban los episodios: la que mas para con `para` <= el de la referencia;
    empate, la que pide mas modelos y mas decisiones seguidas. Si ninguna cabe (la nota sola ya pasa de la
    referencia), la que menos pierde (r1) o menos para (r2)."""
    if modo == "r1":
        ok = [t for t in tabla if t["pierde"] <= ref["pierde"] + 1e-12]
        if not ok:
            return min(tabla, key=lambda t: (t["pierde"], -t["evita"]))
        return max(ok, key=lambda t: (t["evita"], -t["pierde"], t["para"]))
    ok = [t for t in tabla if t["para"] <= ref["para"] + 1e-12]
    if not ok:
        return min(tabla, key=lambda t: (t["para"], -t["m"], -t["k"]))
    return max(ok, key=lambda t: (t["para"], t["m"], t["k"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trazas", required=True, help="trazas sin regla en la fisica en la que se calibra")
    ap.add_argument("--campo", required=True, help="trazas sin regla en campo (todas: dan la referencia)")
    ap.add_argument("--minutos", type=float, default=None, help="minutos de la fisica nueva que se usan")
    ap.add_argument("--modo", choices=("r1", "r2"), required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    campo = episodios(RAIZ / args.campo)
    ref = cuentas(campo, *ACTUAL)
    eps = recortar(episodios(RAIZ / args.trazas), args.minutos)
    tabla = [cuentas(eps, m, k) for m, k in REJILLA]
    mejor = elegir(tabla, ref, args.modo)
    actual = next(t for t in tabla if (t["m"], t["k"]) == ACTUAL)
    out = RAIZ / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    info = {"modo": args.modo, "trazas": args.trazas, "minutos": args.minutos,
            "minutos_usados": sum(e["n_dec"] for e in eps) * DT_DEC / 60.0, "referencia_campo": ref,
            "actual": actual, "elegida": mejor, "spec": spec(mejor["m"], mejor["k"]), "tabla": tabla}
    out.write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(f"{args.out}: {len(eps)} episodios ({info['minutos_usados']:.1f} min); campo con la regla actual: para "
          f"{100 * ref['para']:.1f} %, pierde {100 * ref['pierde']:.1f} %; aqui la actual para {100 * actual['para']:.1f} %, "
          f"pierde {100 * actual['pierde']:.1f} %, evita {actual['evita']} de {actual['n_choca']} -> elegida "
          f"choque={mejor['m']} k={mejor['k']}: para {100 * mejor['para']:.1f} %, pierde {100 * mejor['pierde']:.1f} %, "
          f"evita {mejor['evita']}")


if __name__ == "__main__":
    main()
