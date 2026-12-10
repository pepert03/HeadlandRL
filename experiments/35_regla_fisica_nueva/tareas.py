"""Escribe los ficheros de tareas del experimento 35 (cluster/tareas/lat35_*.txt), una orden por linea.

  python experiments/35_regla_fisica_nueva/tareas.py                  # prueba, trazas, calibracion y referencias
  python experiments/35_regla_fisica_nueva/tareas.py --examenes       # lo llama la calibracion en el CESGA: los
                                                                      # examenes con las reglas que han salido
  python experiments/35_regla_fisica_nueva/tareas.py --candidato r1_30   # confirmacion en eval_set_v12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
EXP = "experiments/35_regla_fisica_nueva"
REG = "experiments/34_latente_fisica_nueva/registrar.py"
DEV, V12 = "data/eval/dev_set_v2.json", "data/eval/eval_set_v12.json"
PY = "$UVRUN python"
# fisica en la que se calibra: (configuracion de las trazas, condiciones del examen)
FISICAS = {"campo": ("reg_campo", "mj1 mj2 mj1s"), "mjl": ("reg_mjl", "mjl mjls"), "mjlr": ("reg_mjlr", "mjlr mjlrs"),
           "mjb": ("reg_mjb", "mjb mjbs"), "mjr": ("reg_mjr", "mjr mjrs")}
VARIANTES = ["r1_30", "r1_180", "r2_30", "r2_180"]
TRAZAS, REGLAS, RAIZ35 = "runs/latente35/trazas", "runs/latente35/reglas", "runs/conjunto35"
MODELOS = "+".join(f"runs/latente31/seed_{s}/modelo.pt" for s in range(3))
SIN = f"{MODELOS}:plan=0:im=10:elige=min"  # sin regla de parar
SS = f"{SIN}:veto=-12:aborta=-42:choque=2:choque_k=2:traza=1"  # ss10_r, la del experimento 33
CP = ("+".join(f"runs/latente25/seed_{s}/modelo.pt" for s in range(3))
      + ":plan=0:mu=filtro:im=10:elige=min:veto=4:aborta=-10")


def examen(ev: str, raiz: str, conds: str, modelo: str) -> str:
    return f'EVAL={ev} RAIZ={raiz} bash experiments/11_robustez/examen.sh $W "{conds}" "{modelo}"'


def escribir(nombre: str, lineas: list[str]) -> None:
    p = RAIZ / "cluster/tareas" / nombre
    p.write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(RAIZ)}: {len(lineas)} lineas (--array=0-{len(lineas) - 1})")


def regla(reglas: str, var: str, fis: str) -> str:
    return json.loads((RAIZ / reglas / f"{var}_{fis}.json").read_text(encoding="utf-8"))["spec"]


def calibrar(trazas: str, reglas: str, var: str, fis: str) -> str:
    modo, minutos = var.split("_")
    return (f"{PY} {EXP}/calibrar.py --trazas {trazas}/{fis} --campo {trazas}/campo --minutos {minutos} "
            f"--modo {modo} --out {reglas}/{var}_{fis}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examenes", action="store_true")
    ap.add_argument("--candidato", choices=VARIANTES, default=None)
    ap.add_argument("--reglas", default=REGLAS)
    ap.add_argument("--eval", default=DEV)
    ap.add_argument("--raiz", default=RAIZ35)
    ap.add_argument("--fisicas", default=" ".join(FISICAS), help="solo para la prueba de funcionamiento")
    ap.add_argument("--out", default="lat35_examenes.txt")
    args = ap.parse_args()
    fisicas = args.fisicas.split()

    if args.examenes:  # una linea por (variante, fisica): la regla calibrada en esa fisica, en sus condiciones
        escribir(args.out, [examen(args.eval, args.raiz, FISICAS[f][1],
                                   f"lat=c35_{v}@{MODELOS}:{regla(args.reglas, v, f)}:traza=1")
                            for v in VARIANTES for f in fisicas])
        return

    if args.candidato:  # confirmacion: ladera, la apartada y campo, con las reglas calibradas en dev
        v = args.candidato
        conds = "mjl mjls mjlr mjlrs mj1 mj2 mj1s"
        escribir("lat35_conf.txt",
                 [examen(V12, RAIZ35, FISICAS[f][1], f"lat=c35_{v}@{MODELOS}:{regla(REGLAS, v, f)}:traza=1")
                  for f in ("mjl", "mjlr", "campo")]
                 + [examen(V12, "runs/conjunto33", conds, f"lat=ss10_r@{SS}"),
                    examen(V12, "runs/conjunto34", conds, f"lat=sr_ss10@{SIN}"),
                    examen(V12, "runs/conjunto27", conds, f"lat=cp10_v4a@{CP}")]
                 + [examen(V12, "runs/fisica20", c, "octava") for c in conds.split()])
        return

    # trazas sin regla de parar (180 minutos por fisica), en escenarios de la biblioteca
    escribir("lat35_trazas.txt", [f'{PY} {REG} --config configs/{FISICAS[f][0]}.yaml --modelo "{SIN}:traza=1" '
                                  f"--minutos 180 --procesos $W --seed 35 --out {TRAZAS}/{f}" for f in FISICAS])
    # calibrar las 20 reglas y escribir los examenes (los lanza el trabajo siguiente)
    escribir("lat35_calibra.txt", [" && ".join([calibrar(TRAZAS, REGLAS, v, f) for v in VARIANTES for f in FISICAS]
                                               + [f"$UVRUN python {EXP}/tareas.py --examenes"])])
    # referencias en lo que no se ha examinado: la fisica apartada; y sin regla en todas
    escribir("lat35_refs.txt", [
        examen(DEV, "runs/conjunto33", "mjlr mjlrs", f"lat=ss10_r@{SS}"),
        examen(DEV, "runs/conjunto27", "mjlr mjlrs", f"lat=cp10_v4a@{CP}"),
        examen(DEV, "runs/conjunto34", "mj1 mj2 mj1s mjlr mjlrs mjb mjbs mjr mjrs", f"lat=sr_ss10@{SIN}"),
        examen(DEV, "runs/fisica20", "mjlr", "octava"),
        examen(DEV, "runs/fisica20", "mjlrs", "octava")])
    # prueba de funcionamiento, en runs/prueba35 (20 escenarios, pocos minutos): nada de lo que mide es resultado
    P, mini = "runs/prueba35", "runs/prueba35/mini.json"
    esc = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
           f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
    pasos = [f"{PY} -m pytest tests/test_regla_fisica.py tests/test_fisica_nueva.py tests/test_parar.py -q",
             f"rm -rf {P} && mkdir -p {P}", esc]
    pasos += [f'{PY} {REG} --config configs/{FISICAS[f][0]}.yaml --modelo "{SIN}:traza=1" --minutos 6 --procesos 4 '
              f"--seed 35 --out {P}/trazas/{f}" for f in ("campo", "mjl")]
    pasos += [f"ls {P}/trazas/campo/trazas_00.jsonl {P}/trazas/mjl/trazas_03.jsonl > /dev/null"]
    pasos += [calibrar(f"{P}/trazas", f"{P}/reglas", v, f).replace("--minutos 30", "--minutos 3")
              for v in VARIANTES for f in ("campo", "mjl")]
    pasos += [f"$UVRUN python {EXP}/tareas.py --examenes --reglas {P}/reglas --eval {mini} --raiz {P} "
              f"--fisicas mjl --out lat35_prueba_ex.txt",
              "head -1 cluster/tareas/lat35_prueba_ex.txt | cut -c1-200",
              "eval \"$(head -1 cluster/tareas/lat35_prueba_ex.txt)\"",
              f"ls {P}/c35_r1_30/mjl/exam_mini/summary.json {P}/c35_r1_30/mjls/exam_mini/summary.json > /dev/null",
              examen(mini, P, "mjlr", f"lat=ss10_r@{SS}"),
              f"ls {P}/ss10_r/mjlr/exam_mini/summary.json > /dev/null && echo PRUEBA_OK"]
    escribir("lat35_prueba.txt", [" && ".join(pasos)])


if __name__ == "__main__":
    main()
