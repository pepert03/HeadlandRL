"""Examen de la alarma de parada (o del escudo): F_pert con ella frente a F_pert solo, por nivel de dinamica
no modelada.

Empareja escenario a escenario (F_pert es determinista: hasta que salta la alarma o interviene el escudo,
los dos episodios son iguales) runs/mundo/<cond>/seed_<s>/nivel_<L>/ con
runs/comparar_estimadores/seed_<s>/F_pert/nivel_<L>/.

Criterio de la alarma (fijado antes de examinar): sirve si reduce los choques de F_pert (todos los
escenarios del examen; Welch, p < 0,05) en los tres niveles, interrumpiendo de media como mucho el 5 % de
las maniobras que F_pert completa. Criterio del escudo: mejora el exito sobre factibles (Welch, p < 0,05)
en algun nivel sin empeorar en ninguno.

  uv run python experiments/04_modelo_mundo_latente/analizar_parada.py [--cond escudo]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]


def load(p: Path) -> dict[int, dict]:
    with open(p / "exam_eval_set_v1/episodes.csv", newline="") as f:
        return {int(r["id"]): r for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="parada", choices=["parada", "escudo"])
    cond = ap.parse_args().cond
    for L in ("0", "0.5", "1"):
        rows = []
        mism = 0
        for s in range(10):
            pa, pb = ROOT / f"runs/mundo/{cond}/seed_{s}/nivel_{L}", ROOT / f"runs/comparar_estimadores/seed_{s}/F_pert/nivel_{L}"
            if not ((pa / "exam_eval_set_v1/episodes.csv").exists() and (pb / "exam_eval_set_v1/episodes.csv").exists()):
                continue
            a, b = load(pa), load(pb)
            ids = sorted(set(a) & set(b))
            feas = [i for i in ids if b[i]["feasible"] == "1"]
            ok = [i for i in feas if b[i]["success"] == "1"]
            col = [i for i in ids if b[i]["collided"] == "1"]
            inf = [i for i in ids if b[i]["feasible"] == "0"]
            # sin alarma, el episodio debe ser identico al de F_pert solo
            mism += sum(a[i]["success"] != b[i]["success"] or a[i]["collided"] != b[i]["collided"]
                        for i in ids if a[i]["trigger"] == "")
            fired = [i for i in ids if a[i]["trigger"] != ""]
            rows.append({
                "paradas": len(fired) / len(ids),
                # de los episodios con alarma, que habria hecho F_pert solo
                "iba_a_chocar": np.mean([b[i]["collided"] == "1" for i in fired]) if fired else np.nan,
                "iba_a_completar": np.mean([b[i]["success"] == "1" for i in fired]) if fired else np.nan,
                "exito_b": np.mean([int(b[i]["success"]) for i in feas]),
                "exito_a": np.mean([int(a[i]["success"]) for i in feas]),
                "choque_b": np.mean([int(b[i]["collided"]) for i in ids]),
                "choque_a": np.mean([int(a[i]["collided"]) for i in ids]),
                "innecesarias": np.mean([a[i]["trigger"] != "" and a[i]["success"] == "0" for i in ok]),
                "evitados": np.mean([a[i]["collided"] == "0" for i in col]) if col else np.nan,
                "imposibles_b": np.mean([b[i]["collided"] == "0" for i in inf]) if inf else np.nan,
                "imposibles_a": np.mean([a[i]["collided"] == "0" for i in inf]) if inf else np.nan,
            })
        if not rows:
            continue
        m = {k: np.array([r[k] for r in rows]) for k in rows[0]}
        p_col = stats.ttest_ind(m["choque_a"], m["choque_b"], equal_var=False).pvalue
        p_ok = stats.ttest_ind(m["exito_a"], m["exito_b"], equal_var=False).pvalue
        print(f"nivel {L} (n={len(rows)}): choques {m['choque_b'].mean():.1%} -> {m['choque_a'].mean():.1%} "
              f"(p={p_col:.3g}), evitados {np.nanmean(m['evitados']):.1%}; exito {m['exito_b'].mean():.1%} -> "
              f"{m['exito_a'].mean():.1%} (p={p_ok:.3g}); paradas innecesarias {m['innecesarias'].mean():.1%}; "
              f"reconoce imposibles {np.nanmean(m['imposibles_b']):.1%} -> {np.nanmean(m['imposibles_a']):.1%}; "
              f"episodios sin alarma distintos de F_pert: {mism}")
        print(f"   con alarma {m['paradas'].mean():.1%} de los episodios; en ellos F_pert solo iba a chocar en el "
              f"{np.nanmean(m['iba_a_chocar']):.1%} y a completar en el {np.nanmean(m['iba_a_completar']):.1%}")


if __name__ == "__main__":
    main()
