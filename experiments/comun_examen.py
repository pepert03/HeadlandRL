"""Utilidades comunes para comparar examenes escenario a escenario (experimentos 18, 19 y 20)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def pbin(x: int, y: int) -> float:
    """McNemar exacto (binomial a dos colas) con x y y pares discordantes."""
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def leer(modelo: str, cond: str, examen: str, raices: tuple[str, ...]) -> dict | None:
    """episodes.csv del primer sitio donde este: {id: fila}."""
    for raiz in raices:
        f = ROOT / raiz / modelo / cond / f"exam_{examen}" / "episodes.csv"
        if f.exists():
            with open(f, encoding="utf-8") as fh:
                return {int(r["id"]): r for r in csv.DictReader(fh)}
    return None


def juntar(*ds: dict) -> dict:
    """Varias condiciones como un solo examen: {(condicion, id): fila}."""
    return {(k, i): r for k, d in enumerate(ds) for i, r in d.items()}


def exito(d: dict) -> float:
    pos = [r for r in d.values() if int(r["feasible"])]
    return 100.0 * sum(int(r["success"]) for r in pos) / max(len(pos), 1)


def choques(d: dict) -> float:
    return 100.0 * sum(int(r["collided"]) for r in d.values()) / max(len(d), 1)


def pares(a: dict, b: dict, campo: str, solo_posibles: bool = False, solo_imposibles: bool = False) -> tuple[int, int]:
    """(solo a, solo b) en `campo` ('success' o 'collided') sobre los escenarios comunes."""
    ids = [i for i in a if i in b and (not solo_posibles or int(a[i]["feasible"]))
           and (not solo_imposibles or not int(a[i]["feasible"]))]
    x = sum(int(a[i][campo]) and not int(b[i][campo]) for i in ids)
    y = sum(int(b[i][campo]) and not int(a[i][campo]) for i in ids)
    return x, y


def limite_sup(a: dict, b: dict, campo: str = "collided", z: float = 1.96) -> float:
    """Limite superior del 95 % de la diferencia (a - b) de proporciones emparejadas, en puntos."""
    ids = [i for i in a if i in b]
    n = len(ids)
    x, y = pares(a, b, campo)
    d = (x - y) / n
    se = math.sqrt(max(x + y - (x - y) ** 2 / n, 0.0)) / n
    return 100.0 * (d + z * se)
