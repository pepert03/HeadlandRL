# 13 · Entrenar con el fin de calle oblicuo

**Pregunta.** Medido sin reentrenar (experimento 11, 17 nov), el mejor modelo aguanta un fin de calle oblicuo hasta unos ±10°, pero pierde 9–13 puntos con ±20° y 22–33 con ±30°. Ninguna política de su reserva ha practicado esa maniobra. ¿Se recupera entrenando políticas con el ángulo variado y añadiéndolas a la reserva?

## Qué cambia

- **Biblioteca nueva** (`data/libraries/joint_obl_v1.npz`): como la de siempre (vehículos y viñedos variados, semilla 3 en lugar de 1), pero el ángulo del fin de calle de cada escenario se sortea entre −35° y +35°. El camino guía se planifica con las filas escalonadas.
  ```bash
  uv run python scripts/build_scenario_library.py --mode joint --n 3000 --seed 3 --angulo-max 35 --out data/libraries/joint_obl_v1.npz
  ```
- **La observación no cambia.** El ángulo no se da como dato: va implícito en la posición del destino, que la política ya recibe (antes estaba siempre a la altura de la salida). Así:
  - se puede partir de las políticas ya entrenadas;
  - las nuevas entran en la reserva del planificador sin tocar nada más;
  - el alumno sigue recibiendo los 3 números del viñedo del mapa.
- `DomainRanges.end_angle_deg` (por defecto `(0, 0)`, el sorteo de siempre) y el ángulo se sortea el último, así que el resto de cada escenario no cambia (`tests/test_oblicuo_entreno.py`).

## Entrenamientos

| Condición | Qué es | Pasos |
|---|---|---|
| `E_pert_obl` | E_pert **afinado** con la biblioteca oblicua (misma semilla) | 5 M |
| `E_pert_obl0` | Lo mismo, **desde cero** (secundario: ¿ayuda partir de E_pert?) | 10 M |
| `F_pert_obl` | Alumno de `E_pert_obl` | 12 × 200 k |

Todos eligen `best_model` con 200 escenarios de la biblioteca apartados del entrenamiento.

## Protocolo (fijado el 17 de noviembre, antes de entrenar)

- **Exámenes:** los del experimento 11 (`eval_set_v2_oblicuo_{m30,m20,m10,p10,p20,p30}`) y el examen nuevo con 0° (`eval_set_v2`). Perturbaciones medias. Ninguno comparte escenarios con la biblioteca.
- **Modelo principal (`obl_E`):** la séptima ronda con las 10 semillas de `E_pert_obl` añadidas a la reserva (80 políticas).
- **Criterio de éxito.** Se adopta como mejor modelo si, frente a la séptima ronda y escenario a escenario:
  - gana **al menos 5 puntos de media en ±20° y ±30°**;
  - **no pierde más de 1 punto** con 0° ni con ±10°;
  - no choca más (menos del 1 % de los escenarios en cada examen).
- **Secundarios (sin criterio):**
  - cada oráculo `E_pert_obl` frente a su `E_pert` (10 semillas): cuánto aprende una política sola;
  - afinado (`E_pert_obl`) frente a desde cero (`E_pert_obl0`);
  - el alumno `F_pert_obl` frente a `F_pert` (10 semillas), y el planificador con `F_pert_obl` como política propia (`obl_F`);
  - tiempo por decisión.
- **Sin ajustar nada a los exámenes.** Si algo se cambia tras verlos, se elige con escenarios de la biblioteca y se dice.

## En el CESGA

```bash
sbatch --export=ALL,MODE=joint,N=3000,SEMILLA=3,ANGULO=35,NOMBRE=joint_obl_v1 cluster/library.sbatch
sbatch --array=0-9 --dependency=afterok:<biblioteca> --export=ALL,COND=E_pert_obl,NO_EXAM=1 cluster/train.sbatch
sbatch --array=0-4 --dependency=afterok:<biblioteca> --export=ALL,COND=E_pert_obl0,NO_EXAM=1 cluster/train.sbatch
sbatch --array=0-9 --dependency=aftercorr:<E_pert_obl> --export=ALL,COND=F_pert_obl cluster/train_F.sbatch
sbatch --array=0-6 --dependency=afterany:<E_pert_obl> --export=ALL,TAREAS=cluster/tareas/obl13_examen.txt cluster/lote.sbatch
sbatch --array=0-6 --dependency=afterany:<F_pert_obl> --export=ALL,TAREAS=cluster/tareas/obl13_alumnos.txt cluster/lote.sbatch
```

Resultados en `runs/zs/oblicuo_*/{obl_E,obl_F,oraculos,alumnos}/` y, con 0°, en `runs/robustez/`. `examen.sh` salta lo que ya está hecho: si `E_pert_obl0` no ha terminado cuando se pasan los exámenes, basta relanzar la línea.

## Resultado (17 nov)

Maniobras posibles completadas, en los mismos escenarios. Perturbaciones medias.

| Fin de calle | Séptima ronda | `obl_E` | Pierde / gana | Choques | Tiempo por decisión |
|---|---|---|---|---|---|
| −30° | 57,9 % | **79,6 %** | 2 / 125 | 0 → 0 % | 432 → 371 ms |
| −20° | 82,9 % | 85,0 % | 6 / 18 | 0 → 0 % | 323 → 300 ms |
| −10° | 91,2 % | 91,0 % | 4 / 3 | 0 → 0 % | 281 → 289 ms |
| 0° | 93,5 % | 93,5 % | 2 / 2 | 0,2 → 0,2 % | 256 → 244 ms |
| +10° | 92,8 % | 92,6 % | 6 / 5 | 0 → 0 % | 304 → 298 ms |
| +20° | 80,5 % | **90,3 %** | 4 / 58 | 0 → 0 % | 373 → 311 ms |
| +30° | 71,7 % | **82,2 %** | 18 / 76 | 0,2 → 0 % | 407 → 301 ms |

- **Criterio: se cumple.** +11,0 puntos de media con ±20° y ±30°; −0,2 / 0,0 / −0,2 con −10°, 0° y +10°; 1 choque en 4.168 episodios.
- **Políticas solas** (media de repeticiones, con ±30°): E_pert 3–10 %, E_pert_obl 20–28 %, E_pert_obl0 27–45 %; todas chocan en la mitad o más. Con 0°: 57,6 / 51,4 / 57,0 %. Desde cero tiende a ser mejor que afinar (5 repeticiones, mucha dispersión).
- Dos exámenes de `E_pert_obl0` (semilla 1, ±10°) se pasaron antes de que terminara su entrenamiento y se repitieron (`cluster/tareas/obl13_rehacer.txt`).
- Análisis: `uv run python experiments/13_oblicuo/analizar.py`.
- **Alumnos (secundario):** `F_pert_obl` rinde como `E_pert_obl` (19–48 % con los ángulos oblicuos; 51,2 % con 0°, frente a 57,8 % de F_pert). `obl_F` (alumno oblicuo como política propia) da lo mismo que `obl_E` salvo −20° (88,4 % frente a 85,0 %, p < 0,001). No se adopta: el modelo principal estaba fijado de antemano.
- **Decisión (17 nov): `obl_E` pasa a ser el mejor modelo, con el nombre de octava ronda** (`octava` en `experiments/11_robustez/examen.sh`). Con el fin de calle perpendicular da lo mismo que la séptima en las seis condiciones (sin perturbaciones, medias, máximas, sensores, dinámica desconocida y las dos): 96,9 / 93,5 / 89,6 / 92,4 / 91,5 / 91,3 %, ninguna diferencia significativa (p ≥ 0,5).

## Límites

- Una sola forma de parcela oblicua: fin de calle recto, cabecera paralela a él. No cubre cabeceras en cuña ni fines de calle curvos.
- El ángulo se da por conocido (sale del mapa).
