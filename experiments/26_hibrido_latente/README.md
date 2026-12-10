# Experimento 26 · Menos choques: margen en el filtro y las políticas latentes dentro del planificador

**Pregunta:** el modelo latente del experimento 25 completa tantas maniobras como la octava ronda sin conocer el vehículo, pero choca más y depende de la repetición. ¿Se corrige sin entrenar nada, con una de estas dos cosas?

**De dónde sale.** Experimento 25 (no confirmado: 85,4 % frente a 83,8 % en `eval_set_v6`, chocando en el 13,2 % frente al 8,2 %; repeticiones entre el 81 % y el 91 %). Pedido el 2 de diciembre de 2026: "consigue mejorarlo más".

## Qué se prueba (fijado el 2 dic 2026, antes de lanzar)

No se entrena nada. Tres variantes, las tres con los modelos del experimento 25 (`runs/latente25`):

| Nombre | Qué es |
|---|---|
| `lat5fm_pi` | la política latente sola, como en el experimento 25, pero con el filtro admitiendo más discrepancia (`sens=1`, el margen que se le da cuando hay ruido de sensores). En el experimento 24 pareció reducir el error en la distancia entre ejes. 3 semillas |
| `oct_lat` | la octava ronda con las 3 políticas latentes añadidas a su reserva (`rollout.py`, opción `lat=`). El planificador imagina cada candidata con su simulador y varios vehículos posibles, como siempre, y elige; las latentes compiten con las 80 de siempre |
| `oct0_lat` | lo mismo sobre la octava ronda sin la corrección aprendida (`oct_sin`), que en MuJoCo es la mejor de las dos |

- **Por qué el híbrido:** ataca las dos pegas a la vez. El planificador descarta la candidata que imagina chocando (choques), y tiene las tres repeticiones para elegir (que no dependa de una).
- **Por qué puede no funcionar:** el simulador interno del planificador no tiene la física de MuJoCo. Si no distingue cuándo una política latente va mejor, no la elegirá; y cada decisión tarda más.
- En el híbrido, las políticas latentes reciben el vehículo del filtro recortado al rango de entrenamiento y mantienen cada orden 5 pasos, como al entrenarse.
- No hay segunda tanda: no se ajusta ninguna opción con el resultado delante.

## Con qué se compara

`dev_set_v2`, `mj1` y `mj2` juntas, McNemar exacto escenario a escenario. Criterio de siempre: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso.

- **P1 · ¿Aporta el margen del filtro?** `lat5fm_pi` frente a `lat5f_pi`, semilla a semilla (la 1 es la que decide; 86,4 % y 10,8 % de choques).
- **P2 · ¿Aportan las políticas latentes al planificador?** `oct_lat` frente a `octava` (81,2 %; 8,6 %) y `oct0_lat` frente a `oct_sin` (87,0 %; 7,9 %).
- **P3 · ¿Hay un candidato a mejor modelo en esta física?** Es candidato la variante que más maniobras complete entre las que cumplan las tres cosas: supera a `octava` con el criterio; su porcentaje de choques no es mayor que el de `octava`, sin test (más estricto que el criterio: el experimento 25 enseñó que "no se distingue" no basta); y no "no llega" frente a `oct_sin`.
- **Si hay candidato,** se confirma una sola vez en un examen nuevo (`eval_set_v7`, semilla 2034, 1 200 escenarios), frente a `octava` (decide, con las dos condiciones de maniobras y choques de arriba) y frente a `oct_sin` (se informa).
- **Se da además:** el tiempo por decisión, cuántas veces elige el planificador una política latente y el desglose por terreno.

**Cautelas escritas antes de ver nada:**

- En el experimento 25, una ventaja de 5 puntos en este conjunto de desarrollo se quedó en 1,6 en el examen. `octava` sube y baja 2–3 puntos entre conjuntos. Lo que salga aquí es una pista hasta que se confirme.
- Todo sigue medido solo en MuJoCo. El criterio de seguridad con el que se adoptó la octava ronda (en el simulador propio) no se mide aquí.
- Antes de escribir estas reglas se hizo una prueba de funcionamiento con 10 escenarios del conjunto de desarrollo, una reserva de una sola política y un modelo latente del experimento 23: el planificador eligió la política latente en buena parte de los pasos y completó 8 (6 sin ella), con 1 choque (0 sin ella). No se cambió nada a raíz de ella.

## Resultado en desarrollo (3 dic 2026)

**En una línea:** el margen del filtro no aporta; las políticas latentes dentro del planificador sí: suman 4–5 puntos a las dos versiones de la octava ronda, y sobre la versión sin corrección (`oct0_lat`) lo hacen sin chocar más: 91,3 %.

Los cinco exámenes acabaron bien. `dev_set_v2`, `mj1` y `mj2` juntas, maniobras posibles completadas y escenarios con choque:

| Modelo | Completa | Choca | Tiempo por decisión (mediana) |
|---|---|---|---|
| `octava` | 81,2 % | 8,6 % | 210 ms |
| `oct_sin` | 87,0 % | 7,9 % | 139 ms |
| `lat5f_pi` (experimento 25), semillas 0 / 1 / 2 | 82,5 / 86,4 / 90,1 % | 18,6 / 10,8 / 10,0 % | |
| `lat5fm_pi`, semillas 0 / 1 / 2 | 79,0 / 85,3 / 90,8 % | 20,8 / 11,9 / 8,2 % | |
| `oct_lat` | 86,1 % | 10,6 % | 243 ms |
| **`oct0_lat`** | **91,3 %** | **8,3 %** | 153 ms |

- **P1 · ¿Aporta el margen del filtro? No: empata.** Semilla 1: −1,1 puntos (26 escenarios a favor, 38 en contra, p = 0,17), choques 11,9 % frente a 10,8 % (p = 0,10). El error en la distancia entre ejes sí baja (0,14 frente a 0,22), pero no se traduce en conducir mejor. Las otras semillas van cada una por su lado: la 0 empeora (−3,5, p < 0,0001), la 2 choca menos (8,2 % frente a 10,0 %, p = 0,0003).
- **P2 · ¿Aportan las políticas latentes al planificador? Sí en maniobras; en choques depende de la versión.**
  - `oct0_lat` frente a `oct_sin`: **supera.** +4,4 puntos (64 / 17, p < 0,0001), choques 8,3 % frente a 7,9 % (50 / 45, p = 0,68).
  - `oct_lat` frente a `octava`: +4,9 puntos (75 / 22, p < 0,0001), pero choca más (10,6 % frente a 8,6 %; 70 / 46, p = 0,032). Por el criterio no es "supera".
- **P3 · Candidato: `oct0_lat`.** Supera a `octava` (+10,1 puntos; 123 / 14, p < 0,0001), choca en el 8,3 % (no más que el 8,6 % de `octava`) y supera también a `oct_sin`. `oct_lat` y `lat5fm_pi` (semilla 1) quedan fuera por chocar más que `octava`.

**Cuánto usa el planificador las políticas latentes.** En la mitad de los episodios no las elige nunca (49 % en `oct0_lat`, 45 % en `oct_lat`); de media conducen el 27 % y el 19 % de los pasos. No se reparten al azar: en `oct0_lat`, los episodios sin política latente acaban bien en el 95,4 % (son los fáciles), y aquellos donde conduce más del 60 % del tiempo, en el 92,9 %. Los peores son los intermedios (72 % cuando conduce entre el 20 % y el 60 %), que son maniobras donde el planificador va cambiando de candidata.

**Por condición** (`octava` / `oct_sin` / `lat5f_pi` s1 / `oct_lat` / `oct0_lat`): `mj0` 89,9 / 90,9 / 88,1 / 95,7 / 96,5 %; `mj1` 88,8 / 90,9 / 88,3 / 93,9 / 95,7 %; `mj2` 73,6 / 83,1 / 84,5 / 78,4 / 87,0 %; `mj1s` 92,7 / 92,0 / 92,6 / 96,8 / 96,1 %. La mejora de `oct0_lat` aparece en los cuatro terrenos, y en los tres primeros con tantos choques como `oct_sin` o menos (2,7 / 4,3 / 12,3 % frente a 3,8 / 4,8 / 11,0 %).

**Por tipo de escenario** (`octava` / `oct_sin` / `oct0_lat`): `id` 80,0 / 85,8 / 88,8 %; `ood_geometry` 93,7 / 98,3 / 99,6 %; `ood_dynamics` 70,1 / 80,8 / 87,5 %; `ood_joint` 89,0 / 92,8 / 94,9 %; `feasibility_edge` 61,5 / 63,5 / 80,2 %. Donde más suma es en los escenarios al límite, y ahí también es donde más choca (22,0 %, frente a 19,0 % de `oct_sin` y 12,0 % de `octava`).

**El coste:** 14 ms más por decisión (153 frente a 139), un 10 %.

## Confirmación en `eval_set_v7` (fijada el 3 dic 2026, antes de generarlo y lanzarla)

Como estaba escrito, se confirma una sola vez:

- **Examen nuevo:** `eval_set_v7`, generado como los anteriores (1 200 escenarios: 240 por familia, 200 al límite y 40 nominales; mitad de giros a izquierdas) con la semilla 2034, que no se ha usado. `mj1` y `mj2` juntas.
- **Modelo:** `oct0_lat`, tal cual, con las tres políticas latentes del experimento 25.
- **Comparación que decide:** frente a `octava`. Se confirma si completa al menos 1,5 puntos más con p < 0,05 **y** su porcentaje de choques no es mayor que el de `octava` (sin test: un solo punto porcentual por encima ya es "no confirmado").
- **Se informa además, sin que decida nada:** frente a `oct_sin`, con el criterio de siempre.
- **No cambia por sí solo el mejor modelo del proyecto:** sigue medido solo en MuJoCo, y el criterio de seguridad con el que se adoptó la octava ronda (en el simulador propio) no se mide aquí.

## Resultado de la confirmación (3 dic 2026)

**En una línea: no confirmado, por los choques.** Las maniobras se confirman con holgura (90,6 % frente a 82,9 %), pero `oct0_lat` choca en el 9,8 % de los escenarios y `octava` en el 8,1 %.

El examen y los seis trabajos acabaron bien. `eval_set_v7` (1 073 escenarios posibles de 1 200), `mj1` y `mj2` juntas:

| Modelo | Completa | Choca | Tiempo por decisión (mediana) |
|---|---|---|---|
| `octava` | 82,9 % | 8,1 % | 215 ms |
| `oct_sin` | 86,0 % | 9,0 % | 132 ms |
| `oct0_lat` | **90,6 %** | 9,8 % | 154 ms |

- **Frente a `octava` (decide): no confirmado.** +7,7 puntos (213 escenarios a favor, 47 en contra, p < 0,0001), pero choca más: 9,8 % frente a 8,1 %. La regla era "no mayor, sin test"; además aquí la diferencia sí se distingue del azar (151 / 110, p = 0,013).
- **Frente a `oct_sin` (se informa): supera.** +4,6 puntos (126 / 28, p < 0,0001), choques 9,8 % frente a 9,0 % (107 / 88, p = 0,20). Es la misma ventaja que en desarrollo (+4,4).
- **Lo que no se repitió es el punto de partida.** En desarrollo `oct_sin` chocaba algo menos que `octava` (7,9 % frente a 8,6 %); en este examen, algo más (9,0 % frente a 8,1 %). Las políticas latentes añaden otros 0,8 puntos de choques (en desarrollo, 0,4), sin distinguirse del azar.
- **Por terreno:** `mj1` 95,6 % (5,5 % de choques) frente a 90,6 % (4,2 %) de `octava`; `mj2` 85,6 % (14,2 %) frente a 75,1 % (12,1 %).
- **Por tipo de escenario** (`octava` / `oct_sin` / `oct0_lat`, con choques entre paréntesis): `id` 82,8 (8,5) / 86,2 (7,9) / 91,5 (7,5) %; `ood_geometry` 89,1 (4,0) / 92,7 (4,8) / 95,6 (3,5) %; `ood_dynamics` 79,1 (6,9) / 83,0 (8,1) / 86,8 (9,8) %; `ood_joint` 91,4 (3,5) / 93,1 (4,0) / 95,2 (3,1) %; `feasibility_edge` 58,1 (17,8) / 61,1 (21,0) / 75,8 (27,8) %. En tres de las cinco familias choca menos que `octava`. El exceso de choques está en los escenarios al límite (10 puntos más) y en los vehículos no vistos (3 puntos más).
- **Uso de las políticas latentes:** igual que en desarrollo (27 % de los pasos; en el 49 % de los episodios, nunca).

## Conclusión

- **La octava ronda sigue siendo el mejor modelo adoptado.** `oct0_lat` completa 8 puntos más de maniobras en MuJoCo, confirmado, pero no pasa la condición de choques.
- **Lo que queda establecido:** las políticas del modelo latente, como candidatas del planificador, suman 4–5 puntos de maniobras a la versión sin corrección sin que se le distingan más choques, en dos conjuntos distintos y con un 10 % más de tiempo de cálculo. Es la primera vez que algo aprendido como modelo del mundo mejora al modelo escrito a mano.
- **Dar margen al filtro no sirve** para el modelo latente solo.
- **Dónde está el problema de los choques:** en los escenarios al límite. Ahí las políticas latentes completan muchas maniobras que nadie más completa, y chocan en otras. El planificador las elige porque su simulador interno no ve venir ese choque.
- **No se ha tocado nada después de ver el examen.** `eval_set_v7` queda usado.

## Uso

```bash
sbatch --job-name=hib26 --array=0-4 --export=ALL,TAREAS=cluster/tareas/hib26_dev.txt cluster/lote.sbatch
# confirmación: examen nuevo y exámenes
sbatch --job-name=gen7 --array=0 --export=ALL,TAREAS=cluster/tareas/hib26_v7_gen.txt cluster/lote.sbatch
sbatch --job-name=hib26c --array=0-5 --export=ALL,TAREAS=cluster/tareas/hib26_conf.txt cluster/lote.sbatch
```

Los exámenes quedan en `runs/latente21/lat5fm_pi_s<n>/` y en `runs/hibrido26/`.
