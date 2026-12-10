"""Escribe los ficheros de tareas del experimento 34 (cluster/tareas/lat34_*.txt), una orden por linea.

  python experiments/34_latente_fisica_nueva/tareas.py                 # prueba de funcionamiento y paso A
  python experiments/34_latente_fisica_nueva/tareas.py --fisica mjb    # paso B, con la fisica que salga del paso A
  python experiments/34_latente_fisica_nueva/tareas.py --fisica mjb --candidato m30   # confirmacion
"""
from __future__ import annotations

import argparse
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
EXP = "experiments/34_latente_fisica_nueva"
REGLA = "plan=0:im=10:elige=min:veto=-12:aborta=-42:choque=2:choque_k=2:traza=1"  # la del experimento 33
FISICAS = ("mjr", "mjb", "mjl")
VARIANTES = [f"{v}{m}" for v in ("m", "t") for m in (10, 30, 180)]
DEV, V12 = "data/eval/dev_set_v2.json", "data/eval/eval_set_v12.json"
PY = "$UVRUN python"


def modelos(carpeta: str) -> str:
    return "+".join(f"{carpeta}/seed_{s}/modelo.pt" for s in range(3))


SS = f"{modelos('runs/latente31')}:{REGLA}"
CP = f"{modelos('runs/latente25')}:plan=0:mu=filtro:im=10:elige=min:veto=4:aborta=-10"


def examen(ev: str, raiz: str, conds: str, modelo: str) -> str:
    return f'EVAL={ev} RAIZ={raiz} bash experiments/11_robustez/examen.sh $W "{conds}" "{modelo}"'


def referencias(ev: str, conds: list[str]) -> list[str]:
    """ss10_r y cp10_v4a en todas las condiciones (una linea cada uno) y octava en una linea por condicion."""
    return ([examen(ev, "runs/conjunto33", " ".join(conds), f"lat=ss10_r@{SS}"),
             examen(ev, "runs/conjunto27", " ".join(conds), f"lat=cp10_v4a@{CP}")]
            + [examen(ev, "runs/fisica20", c, "octava") for c in conds])


def escribir(nombre: str, lineas: list[str]) -> None:
    p = RAIZ / "cluster/tareas" / nombre
    p.write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(RAIZ)}: {len(lineas)} lineas (--array=0-{len(lineas) - 1})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fisica", choices=FISICAS, default=None)
    ap.add_argument("--candidato", choices=VARIANTES, default=None)
    args = ap.parse_args()

    if args.fisica is None:
        # paso A: las tres fisicas no vistas (sin y con ruido) y el simulador propio (base y ambas)
        conds = [f + s for f in FISICAS for s in ("", "s")] + ["base", "ambas"]
        escribir("lat34_fisicas.txt", referencias(DEV, conds))
        # prueba de funcionamiento, en runs/prueba34: nada de lo que mide sirve como resultado (20 escenarios)
        P, mini = "runs/prueba34", "runs/prueba34/mini.json"
        esc = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
               f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
        reaj = lambda v: (f"{PY} {EXP}/reajustar.py --modelo runs/latente31/seed_0/modelo.pt --registros {P}/reg "  # noqa: E731
                          f"--sim {P}/sim --minutos 3 --variante {v} --max-act 60 --cada 20 --out {P}/{v}/seed_0")
        pasos = [
            f"{PY} -m pytest tests/test_fisica_nueva.py tests/test_parar.py -q",
            f"{PY} -m pytest tests/test_latente.py -q",
            f"rm -rf {P} && mkdir -p {P}",
            # el codigo nuevo no cambia lo de antes: ss10_r en mj1 acaba igual que en el experimento 33
            examen(DEV, P, "mj1", f"lat=ss10_r@{SS}"),
            f"{PY} experiments/33_latente_parar/elegir.py --iguales {P}/ss10_r/mj1/exam_dev_set_v2 "
            "runs/conjunto33/ss10_r/mj1/exam_dev_set_v2",
            esc,
            examen(mini, P, "mjr mjb mjl mjrs mjbs mjls base ambas", f"lat=ss10_r@{SS}"),
            f"ls {P}/ss10_r/{{mjr,mjb,mjl,mjrs,mjbs,mjls,base,ambas}}/exam_mini/summary.json > /dev/null",
            f'{PY} {EXP}/registrar.py --config configs/reg_mjb.yaml --modelo "{SS}" --minutos 4 --procesos 4 --out {P}/reg',
            f'{PY} {EXP}/registrar.py --config configs/reg_mjr.yaml --modelo "{SS}" --minutos 2 --procesos 4 --out {P}/reg_r',
            f'{PY} {EXP}/registrar.py --config configs/reg_mjl.yaml --modelo "{SS}" --minutos 2 --procesos 4 --out {P}/reg_l',
            f'{PY} {EXP}/registrar.py --config configs/train_lat_mj_c6s.yaml --modelo "{SS}" --minutos 8 --procesos 4 --out {P}/sim',
            reaj("m"), reaj("t"),
            examen(mini, P, "mjb", f"lat=pr_m@{P}/m/seed_0/modelo.pt:plan=0"),
            examen(mini, P, "mjb", f"lat=pr_t@{P}/t/seed_0/modelo.pt:plan=0"),
            f"ls {P}/pr_m/mjb/exam_mini/summary.json {P}/pr_t/mjb/exam_mini/summary.json > /dev/null",
            # el techo: reanudar el entrenamiento del experimento 31 en la fisica nueva, unos minutos
            f"mkdir -p {P}/techo/seed_0 && cp runs/latente31/seed_0/punto.pt {P}/techo/seed_0/punto.pt",
            f"{PY} experiments/21_latente/entrenar.py --tanda 2 --config configs/train_lat_mj_c6s_mjb.yaml --mu real "
            f"--mem 32 --demo 0 --raiz {P}/techo --seed 0 --horas 0.1 --nucleos $W",
            f"tail -3 {P}/techo/seed_0/progreso.csv; ls {P}/techo/seed_0/modelo.pt && rm -rf {P}/techo/seed_0/datos",
        ]
        escribir("lat34_prueba.txt", [" && ".join(pasos)])
        return

    F, L = args.fisica, f"runs/latente34/{args.fisica}"
    conds = f"{F} {F}s mj1 mj2 mj1s"
    if args.candidato is None:
        escribir("lat34_registros.txt", [
            f'{PY} {EXP}/registrar.py --config configs/reg_{F}.yaml --modelo "{SS}" --minutos 180 --procesos $W '
            f"--out {L}/registros",
            f'{PY} {EXP}/registrar.py --config configs/train_lat_mj_c6s.yaml --modelo "{SS}" --minutos 360 --procesos $W '
            f"--seed 1 --out runs/latente34/sim"])
        escribir("lat34_reajuste.txt", [
            "(for S in 0 1 2; do " + f"{PY} {EXP}/reajustar.py --modelo runs/latente31/seed_$S/modelo.pt "
            f"--registros {L}/registros --sim runs/latente34/sim --minutos {v[1:]} --variante {v[0]} --seed $S "
            f"--out {L}/{v}/seed_$S & done; wait) && ls {L}/{v}/seed_0/modelo.pt {L}/{v}/seed_1/modelo.pt "
            f"{L}/{v}/seed_2/modelo.pt > /dev/null" for v in VARIANTES])
        escribir("lat34_techo.txt", [
            f"mkdir -p {L}/techo/seed_{s} && cp -n runs/latente31/seed_{s}/punto.pt {L}/techo/seed_{s}/punto.pt && "
            f"{PY} experiments/21_latente/entrenar.py --tanda 2 --config configs/train_lat_mj_c6s_{F}.yaml --mu real "
            f"--mem 32 --demo 0 --raiz {L}/techo --seed {s} --horas 1.5 --nucleos $W" for s in range(3)])
        escribir("lat34_dev.txt", [examen(DEV, "runs/conjunto34", conds, f"lat=ra_{v}@{modelos(f'{L}/{v}')}:{REGLA}")
                                   for v in VARIANTES + ["techo"]])
        escribir("lat34_v12.txt", [f"{PY} scripts/build_eval_set.py --n 240 --n-edge 200 --n-nominal 40 --seed 2039 "
                                   f"--mirror-frac 0.5 --workers $W --out {V12}"])
        return
    v = args.candidato
    escribir("lat34_conf.txt", [examen(V12, "runs/conjunto34", conds, f"lat=ra_{x}@{modelos(f'{L}/{x}')}:{REGLA}")
                                for x in (v, "techo")] + referencias(V12, conds.split()))


if __name__ == "__main__":
    main()
