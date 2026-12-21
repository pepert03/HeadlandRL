"""Shared utilities for comparing exams scenario by scenario (experiments 18, 19 and 20)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def binomial_p(x: int, y: int) -> float:
    """Exact McNemar test (two-sided binomial) with x and y discordant pairs."""
    n, k = x + y, min(x, y)
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n) if n else 1.0


def read(model: str, cond: str, exam: str, roots: tuple[str, ...]) -> dict | None:
    """episodes.csv from the first location where it exists: {id: row}."""
    for root in roots:
        f = ROOT / root / model / cond / f"exam_{exam}" / "episodes.csv"
        if f.exists():
            with open(f, encoding="utf-8") as fh:
                return {int(r["id"]): r for r in csv.DictReader(fh)}
    return None


def merge(*ds: dict) -> dict:
    """Several conditions as a single exam: {(condition, id): row}."""
    return {(k, i): r for k, d in enumerate(ds) for i, r in d.items()}


def success(d: dict) -> float:
    feasible = [r for r in d.values() if int(r["feasible"])]
    return 100.0 * sum(int(r["success"]) for r in feasible) / max(len(feasible), 1)


def collisions(d: dict) -> float:
    return 100.0 * sum(int(r["collided"]) for r in d.values()) / max(len(d), 1)


def pairs(a: dict, b: dict, field: str, feasible_only: bool = False, infeasible_only: bool = False) -> tuple[int, int]:
    """(only a, only b) in `field` ('success' or 'collided') over the common scenarios."""
    ids = [i for i in a if i in b and (not feasible_only or int(a[i]["feasible"]))
           and (not infeasible_only or not int(a[i]["feasible"]))]
    x = sum(int(a[i][field]) and not int(b[i][field]) for i in ids)
    y = sum(int(b[i][field]) and not int(a[i][field]) for i in ids)
    return x, y


def upper_limit(a: dict, b: dict, field: str = "collided", z: float = 1.96) -> float:
    """Upper 95 % limit of the difference (a - b) of paired proportions, in percentage points."""
    ids = [i for i in a if i in b]
    n = len(ids)
    x, y = pairs(a, b, field)
    d = (x - y) / n
    se = math.sqrt(max(x + y - (x - y) ** 2 / n, 0.0)) / n
    return 100.0 * (d + z * se)
