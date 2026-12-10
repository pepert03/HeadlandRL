# Experimento 23 · El modelo latente entrenado también con saltos de 5 y 6 calles

**Pregunta:** el fallo del modelo latente en viñedos no vistos, ¿se cierra con solo practicar saltos de más calles?

**De dónde sale.** El desglose hecho al cerrar el experimento 22 mostró que el modelo latente rinde como el planificador con calles o cabeceras más anchas (91–100 %) y se hunde únicamente al saltar 5 o 6 calles (3–18 %, frente al 98 %), cuando en el entrenamiento salta 4 como mucho. Prueba pedida el 1 de diciembre de 2026.

## Qué se entrena (fijado el 1 dic 2026, antes de lanzar)

El modelo pequeño del experimento 21, segunda tanda (`lat2`: capas de 128, en procesador, decidir cada 0,5 s), con **una sola diferencia: la biblioteca de escenarios de entrenamiento.**

- **Biblioteca nueva `joint_c6_v1`:** generada igual que `joint_v1` (2 000 candidatos, mismos rangos de vehículo, calle y cabecera, caminos guía de 5 tramos como mucho), salvo que las calles saltadas se sortean entre 1 y 6 en lugar de entre 1 y 4. Semilla 23, distinta de las de los exámenes.
- **No cambia nada más:** ni el código del modelo, ni la entrada, ni la recompensa, ni el examen. El número de calles le sigue llegando recortado a 4; la distancia a la meta, que es lo que cambia con más calles, ya está en la entrada. Las demostraciones son de políticas que nunca saltaron más de 4 calles.
- **Presupuesto:** 3 semillas, un trabajo de 5,3 horas cada una, modelo del final. **Sin ampliación y sin segunda tanda.**
- **Lo que se sabe de antemano:** un tercio de los episodios será de 5–6 calles, así que hay un tercio menos de práctica en lo de siempre, y esas maniobras son más largas.

## Con qué se compara

`dev_set_v2`, condiciones `mj1` y `mj2` juntas, McNemar exacto escenario a escenario, semilla mediana por maniobras completadas. Modelos nuevos: `lat4_plan` y `lat4_pi` (`runs/latente23`). El "modelo nuevo" de las preguntas es el mejor de los dos por su semilla mediana en todo el conjunto.

Criterio, el de siempre: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso.

- **P1 · ¿Se cierra el fallo?** En los escenarios de 5–6 calles de `ood_geometry` y `ood_joint` (236 casos posibles entre las dos condiciones), el modelo nuevo frente a `lat2_pi` (15,7 % ahí; `octava`, 89,8 %). Se da además la distancia que queda hasta `oct_sin` (94,5 % ahí), con el mismo criterio.
- **P2 · ¿A costa de lo demás?** En el resto de escenarios (4 calles o menos), el modelo nuevo frente a `lat2_pi` (88,8 % ahí; `octava`, 78,8 %; `oct_sin`, 84,8 %). Aquí lo esperable es empatar o perder algo.
- **P3 · ¿Y en conjunto?** En todo el conjunto, frente a `lat2_pi` (72,7 %), `octava` (81,2 %) y `oct_sin` (87,0 %).
- **Si en P3 "supera" a `octava`,** se confirma una sola vez en `eval_set_v3` con `mj1` y `mj2`.

**Cautelas escritas antes de ver nada:**

- La hipótesis salió de mirar este mismo conjunto de desarrollo. El experimento comprueba un arreglo, no descubre nada nuevo en él.
- Con esta biblioteca, saltar 5–6 calles deja de ser "no visto". Un buen resultado dirá que el fallo era de cobertura del entrenamiento, no que el modelo generalice a lo que no ha practicado. Lo que sigue sin ver son las calles y cabeceras más anchas.
- Los escenarios del conjunto de desarrollo no están en la biblioteca (otra semilla), pero salen del mismo generador.

**Lanzado el 2 dic 2026** (biblioteca 12251328, entrenamiento 12251329, exámenes 12251330, encadenados).

## Resultado en desarrollo (2 dic 2026)

**En una línea:** el fallo se cierra del todo, casi sin coste en lo demás, y el modelo latente pasa a superar a la octava ronda en el conjunto de desarrollo.

La biblioteca `joint_c6_v1` salió con 1 963 escenarios (de 2 000 candidatos). Los tres entrenamientos y los exámenes acabaron bien. Curva de entrenamiento en la última hora: 91 %, 90 % y 92 %. `dev_set_v2`, `mj1` y `mj2` juntas, maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Modelo | Todo | 5–6 calles | Resto |
|---|---|---|---|
| `lat4_pi`, semilla 0 (mediana) | 89,1 % (6,2 %) | 97,9 % (0,4 %) | 86,6 % (7,7 %) |
| `lat4_pi`, semilla 1 | 86,1 % (8,2 %) | 92,4 % (4,7 %) | 84,4 % (9,1 %) |
| `lat4_pi`, semilla 2 | 89,1 % (10,3 %) | 94,9 % (3,0 %) | 87,5 % (12,1 %) |
| `lat4_plan`, semilla 0 (mediana) | 85,4 % (11,2 %) | 90,3 % (3,0 %) | 84,0 % (13,3 %) |
| `lat4_plan`, semilla 1 | 83,8 % (15,6 %) | 91,5 % (4,2 %) | 81,6 % (18,4 %) |
| `lat4_plan`, semilla 2 | 86,4 % (13,6 %) | 94,1 % (3,4 %) | 84,2 % (16,1 %) |
| `lat2_pi` (experimento 21) | 72,7 % (16,8 %) | 15,7 % (50,8 %) | 88,8 % (8,4 %) |
| `octava` | 81,2 % (8,6 %) | 89,8 % (4,7 %) | 78,8 % (9,5 %) |
| `oct_sin` | 87,0 % (7,9 %) | 94,5 % (3,0 %) | 84,8 % (9,1 %) |

El modelo nuevo es `lat4_pi`. Sus semillas 0 y 2 empatan en maniobras completadas (957 de 1 074 las dos); como mediana se toma la 0, la que el orden deja en medio. Choca menos que la 2 (6,2 % frente a 10,3 %), así que las comparaciones de choques dependen de esa elección; las de maniobras, no.

- **P1 · ¿Se cierra el fallo? Sí: supera.** En 5–6 calles, 97,9 % frente al 15,7 % de `lat2_pi` (195 escenarios a favor, 1 en contra) y choques del 50,8 % al 0,4 %. Frente a `oct_sin`, empata (+3,4 puntos, p = 0,08); frente a `octava`, supera (+8,1, p = 0,0002).
- **P2 · ¿A costa de lo demás? No llega, por poco.** En el resto, 86,6 % frente a 88,8 % (−2,1 puntos, 26 / 44, p = 0,041), sin chocar más. Es el coste previsto de repartir la práctica. Aun así, ahí supera a `octava` (+7,9, p < 0,0001) y empata con `oct_sin` (+1,8, p = 0,21).
- **P3 · ¿Y en conjunto?** Supera a `lat2_pi` (+16,4 puntos, p < 0,0001; choques 6,2 % frente a 16,8 %). **Supera a `octava`** (+7,9 puntos, 137 / 52, p < 0,0001; choques 6,2 % frente a 8,6 %, menos, p = 0,023). Empata con `oct_sin` (+2,1 puntos, 83 / 60, p = 0,065).
- **Imaginar al conducir sigue sin aportar:** `lat4_plan` frente a `lat4_pi`, semilla 0: −3,7 puntos (p = 0,0002) y más choques.

Por tipo de escenario (`lat4_pi` semilla 0 / `lat2_pi` / `octava` / `oct_sin`): `id` 89,6 / 92,9 / 80,0 / 85,8 %; `ood_geometry` 97,9 / 55,9 / 93,7 / 98,3 %; `ood_dynamics` 75,9 / 78,1 / 70,1 / 80,8 %; `ood_joint` 92,4 / 52,1 / 89,0 / 92,8 %; `feasibility_edge` 84,4 / 90,6 / 61,5 / 63,5 %.

En los escenarios de 5–6 calles que además tienen calle o cabecera más ancha de lo entrenado (172 casos), completa el 97,7 %: esa combinación sí es nueva para él y la resuelve.

**Lo que este resultado no dice** (cautelas escritas antes de lanzar, que siguen valiendo): la hipótesis salió de este mismo conjunto, y saltar 5–6 calles ya no es "no visto". La comparación con `octava` tampoco es entre iguales: el modelo latente se entrena en MuJoCo y recibe los parámetros reales del vehículo y del viñedo; `octava` no ha visto MuJoCo y estima el vehículo mientras conduce.

## Confirmación en `eval_set_v3` (fijada el 2 dic 2026, antes de lanzarla)

Como P3 salió "supera" frente a `octava`, se confirma una sola vez, como estaba escrito:

- **Modelo:** `lat4_pi`, semilla 0 (la mediana de desarrollo). No se elige otra semilla con el examen delante.
- **Examen:** `eval_set_v3` (1 200 escenarios), `mj1` y `mj2` juntas. No se ha usado antes con MuJoCo.
- **Comparación que decide:** frente a `octava`, mismo criterio (al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05).
- **Se informa además, sin que decida nada:** frente a `oct_sin`, las otras dos semillas de `lat4_pi`, `lat2_pi` y el desglose por calles.
- **Sea cual sea el resultado, no cambia el "mejor modelo" del proyecto por sí solo:** la octava ronda se adoptó con un criterio de seguridad en el simulador propio y sin parámetros reales, y eso no se ha medido aquí.

### Resultado de la confirmación (2 dic 2026): se confirma

`eval_set_v3`, `mj1` y `mj2` juntas (2 146 casos posibles), maniobras posibles completadas y escenarios con choque:

| Modelo | Todo | 5–6 calles | Resto |
|---|---|---|---|
| `lat4_pi`, semilla 0 (el fijado) | 87,1 % (5,9 %) | 93,1 % (4,4 %) | 85,2 % (6,3 %) |
| `lat4_pi`, semilla 1 | 83,9 % (7,3 %) | 89,6 % (3,2 %) | 82,0 % (8,5 %) |
| `lat4_pi`, semilla 2 | 88,1 % (9,9 %) | 93,3 % (5,1 %) | 86,4 % (11,3 %) |
| `lat2_pi` (experimento 21) | 70,2 % (17,5 %) | 17,3 % (49,2 %) | 87,1 % (8,5 %) |
| `octava` | 81,0 % (9,0 %) | 88,3 % (6,4 %) | 78,7 % (9,7 %) |
| `oct_sin` | 85,3 % (8,2 %) | 93,8 % (2,1 %) | 82,6 % (9,9 %) |

- **La comparación que decide, frente a `octava`: supera.** +6,1 puntos (243 escenarios a favor, 112 en contra, p < 0,0001) y choca en menos escenarios (5,9 % frente a 9,0 %, 99 / 173, p < 0,0001). En desarrollo eran +7,9 puntos.
- **Frente a `oct_sin` (no decidía):** +1,8 puntos (168 / 130, p = 0,032) y menos choques (5,9 % frente a 8,2 %, p = 0,0008). Con el criterio escrito también es "supera", por poco; en desarrollo era empate.
- **Las tres semillas:** 87,1 %, 83,9 % y 88,1 %. La semilla 1 queda por debajo de `oct_sin`, así que frente a él el resultado depende de la semilla; frente a `octava` no.
- **El fallo sigue cerrado:** en 5–6 calles, 93,1 % frente al 17,3 % de `lat2_pi`; a la par de `oct_sin` (93,8 %), aunque chocando algo más (4,4 % frente a 2,1 %, p = 0,036).
- **El coste en lo demás se repite:** −2,0 puntos frente a `lat2_pi` (p = 0,027), chocando menos.
- **Por tipo de escenario** (`lat4_pi` / `octava` / `oct_sin`): `id` 90,6 / 83,0 / 86,3 %; `ood_geometry` 94,6 / 88,5 / 92,5 %; `ood_dynamics` 78,2 / 74,7 / 80,9 %; `ood_joint` 86,9 / 87,6 / 92,1 %; `feasibility_edge` 80,4 / 60,3 / 62,3 %. Donde menos ventaja tiene es con vehículos no vistos.

`eval_set_v3` queda usado con MuJoCo para esta pregunta. Las cautelas de arriba no cambian: no es una comparación entre iguales, y esto no cambia por sí solo el mejor modelo adoptado del proyecto.

## Uso

```bash
# CESGA: biblioteca, entrenamiento (3 semillas, 32 núcleos) y exámenes, encadenados
sbatch --time=04:00:00 --export=ALL,MODE=joint,N=2000,SEMILLA=23,CALLES=6,NOMBRE=joint_c6_v1 cluster/library.sbatch
sbatch --job-name=lat23 --array=0-2 --export=ALL,TAREAS=cluster/tareas/lat23_entrenar.txt cluster/lote.sbatch
sbatch --job-name=lat23e --array=0-5 --export=ALL,TAREAS=cluster/tareas/lat23_dev.txt cluster/lote.sbatch
uv run python experiments/21_latente/analizar.py --tanda 4 --curva
# confirmación
sbatch --job-name=lat23c --array=0-7 --export=ALL,TAREAS=cluster/tareas/lat23_conf.txt cluster/lote.sbatch
```

Los modelos quedan en `runs/latente23/seed_<n>/` y los exámenes en `runs/latente21/lat4_*_s<n>/<condición>/exam_dev_set_v2/`.
