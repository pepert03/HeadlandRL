"""Experimento 36: examen final en eval_set_v12. Escribe cluster/tareas/lat36_*.txt, una orden por linea.

  python experiments/36_examen_final/tareas.py
"""
from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
V12, DEV = "data/eval/eval_set_v12.json", "data/eval/dev_set_v2.json"
OUT = "runs/final36"
PY = "$UVRUN python"
# condiciones, por grupo
GRUPOS = {"propio": "base sensores reservada ambas", "campo": "mj1 mj2 mj1s", "nuevas": "mjr mjb mjl mjlr"}
LAT31 = "+".join(f"runs/latente31/seed_{s}/modelo.pt" for s in range(3))
LAT25 = "+".join(f"runs/latente25/seed_{s}/modelo.pt" for s in range(3))
SIN = f"{LAT31}:plan=0:im=10:elige=min"
# sistema: lo que entiende examen.sh
SISTEMAS = {
    "clasico": "clasico",                                    # Hybrid A* y seguidor, sin nada aprendido
    "fpert": "fpert",                                        # una sola politica aprendida (alumno de F_pert)
    "octava": "octava",                                      # planificador con politicas y filtro (adoptado)
    "cp10_v4a": f"lat=cp10_v4a@{LAT25}:plan=0:mu=filtro:im=10:elige=min:veto=4:aborta=-10",  # experimento 27
    "ss10_r": f"lat=ss10_r@{SIN}:veto=-12:aborta=-42:choque=2:choque_k=2:traza=1",          # experimentos 31 y 33
    "sr_ss10": f"lat=sr_ss10@{SIN}",                         # el mismo sin regla de parar
}
LENTOS = ("octava", "clasico")  # una linea por condicion (el clasico tarda varios minutos por escenario en MuJoCo)


def examen(ev: str, raiz: str, conds: str, modelo: str) -> str:
    return f'EVAL={ev} RAIZ={raiz} bash experiments/11_robustez/examen.sh $W "{conds}" "{modelo}"'


def escribir(nombre: str, lineas: list[str]) -> None:
    p = RAIZ / "cluster/tareas" / nombre
    p.write_text("\n".join(lineas) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(RAIZ)}: {len(lineas)} lineas (--array=0-{len(lineas) - 1})")


def main() -> None:
    lineas = []
    for s, m in SISTEMAS.items():
        for g, conds in GRUPOS.items():
            if s in LENTOS:
                lineas += [examen(V12, OUT, c, m) for c in conds.split()]
            else:
                lineas.append(examen(V12, OUT, conds, m))
    escribir("lat36_final.txt", lineas)
    # prueba de funcionamiento: 20 escenarios de dev_set_v2 (no de eval_set_v12), una condicion de cada grupo
    P, mini = "runs/prueba36", "runs/prueba36/mini.json"
    esc = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
           f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
    pasos = [f"rm -rf {P} && mkdir -p {P}", esc,
             examen(mini, P, "ambas mj1s mjlr", " ".join(SISTEMAS.values())),
             f"ls {P}/*/*/exam_mini/summary.json | wc -l",
             f"test $(ls {P}/*/*/exam_mini/summary.json | wc -l) -eq {3 * len(SISTEMAS)} && echo PRUEBA_OK"]
    escribir("lat36_prueba.txt", [" && ".join(pasos)])


if __name__ == "__main__":
    main()
