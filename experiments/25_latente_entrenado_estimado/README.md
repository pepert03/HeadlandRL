# Experimento 25 · El modelo latente entrenado con el vehículo estimado

**Pregunta:** el modelo latente pierde 15 puntos cuando recibe el vehículo estimado en lugar del real (experimento 24), porque nunca se entrenó con parámetros equivocados. Si se entrena desde el principio recibiendo la estimación, ¿recupera lo perdido y alcanza a la octava ronda?

**De dónde sale.** Experimento 24: 74,3 % con el vehículo estimado, frente a 89,1 % con el real y 81,2 % de la octava ronda. Entrenamiento pedido el 2 de diciembre de 2026.

## Qué se entrena (fijado el 2 dic 2026, antes de lanzar)

Lo mismo que el experimento 23 (modelo pequeño, segunda tanda, biblioteca `joint_c6_v1` con saltos de 1 a 6 calles), con **una sola diferencia: de dónde salen los 4 parámetros del vehículo que recibe el modelo** (`entrenar.py --mu filtro`).

- **Durante el entrenamiento, cada conductor lleva su propio filtro de partículas,** el de la octava ronda con sus ajustes de siempre (512 partículas, observa cada paso del simulador y se renueva en cada decisión). Lo que el modelo ve y lo que se guarda en los datos es la media del filtro, igual que en el examen. Al empezar cada episodio el filtro no sabe nada.
- **Lo demás no cambia:** los 3 parámetros del viñedo siguen siendo los reales (en el vehículo salen del mapa); la recompensa, la red y el examen, iguales. Las políticas de demostración siguen conduciendo con el vehículo real, porque así se entrenaron; lo que se guarda de sus episodios es lo que vería el modelo.
- **Presupuesto:** 3 semillas, un trabajo de 5,3 horas cada una, modelo del final. **Sin ampliación y sin segunda tanda.**
- **Lo que se sabe de antemano:** el filtro cuesta tiempo en cada decisión, así que se recogen menos datos en las mismas horas. En una prueba local de 3,6 minutos, los conductores que planifican recogieron el 43 % de los datos que sin filtro (472 decisiones frente a 1 102; prueba muy corta, orientativa).
- **Lo que no se toca:** el margen del filtro (`sens`), que en el experimento 24 pareció ayudar. Es otro cambio y pide su propio experimento.

## Con qué se compara

`dev_set_v2`, `mj1` y `mj2` juntas, McNemar exacto escenario a escenario, semilla mediana por maniobras completadas. Modelos nuevos, siempre examinados con el filtro: `lat5f_plan` y `lat5f_pi` (`runs/latente25`). El "modelo nuevo" es el mejor de los dos por su semilla mediana.

Criterio de siempre: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso.

- **P1 · ¿Se arregla entrenando con la estimación?** El modelo nuevo frente a `lat4f_pi`, semilla 0 (74,3 %; choques 18,2 %).
- **P2 · ¿Alcanza al modelo a mano?** Frente a `octava` (81,2 %; 8,6 %), que es la que decide, y frente a `oct_sin` (87,0 %; 7,9 %). Ninguno recibe el vehículo real.
- **P3 · ¿Cuánto queda hasta conocer el vehículo?** Frente a `lat4_pi`, semilla 0 (89,1 %; 6,2 %). Descriptivo.
- **Se da además, como descripción:** `lat5f_plan` frente a `lat5f_pi` (si imaginar aporta ahora), la condición `mj1s`, el desglose por tipo de escenario y la pérdida según el error del filtro.
- **Si en P2 "supera" a `octava`,** se confirma una sola vez en un examen nuevo (`eval_set_v6`, 1 200 escenarios, que se genera entonces), porque `eval_set_v3` ya se usó con MuJoCo.

**Cautelas escritas antes de ver nada:**

- Sigue sin ser una comparación entre iguales del todo: el modelo latente se entrena en MuJoCo y la octava ronda no la ha visto.
- Con menos datos en las mismas horas, un mal resultado puede deberse a eso y no a la idea. Se compara a igual tiempo de reloj, como en el experimento 22.
- En la mitad de los episodios de entrenamiento el vehículo arranca a mitad de maniobra, con el filtro sin saber nada. En el examen eso no pasa.

## Resultado en desarrollo (2 dic 2026)

**En una línea:** entrenar con el vehículo estimado recupera casi todo lo perdido: 86,4 % sin conocer el vehículo, por encima de la octava ronda en maniobras completadas, aunque no en choques.

Los tres entrenamientos y los exámenes acabaron bien. Datos recogidos: 4,0 millones de pasos por semilla (experimento 23: 5,9–6,2), el 66 %; el freno fue menor que en la prueba local. Curva de entrenamiento en la última hora: 90 %, 92 % y 91 %. `dev_set_v2`, `mj1` y `mj2` juntas, maniobras posibles completadas y escenarios con choque:

| Modelo | Semilla 0 | Semilla 1 | Semilla 2 |
|---|---|---|---|
| `lat5f_pi` (política sola) | 82,5 % (18,6 %) | **86,4 % (10,8 %)**, mediana | 90,1 % (10,0 %) |
| `lat5f_plan` (planificando) | 77,4 % (13,2 %) | 82,1 % (12,4 %), mediana | 82,4 % (16,6 %) |
| `lat4f_pi` (experimento 24, entrenado con el real) | 74,3 % (18,2 %) | 70,6 % (24,8 %) | 78,0 % (21,9 %) |
| `lat4_pi` (recibe el vehículo real) | 89,1 % (6,2 %) | 86,1 % (8,2 %) | 89,1 % (10,3 %) |
| `octava` / `oct_sin` | 81,2 % (8,6 %) / 87,0 % (7,9 %) | | |

El modelo nuevo es `lat5f_pi`, semilla 1.

- **P1 · ¿Se arregla entrenando con la estimación? Sí: supera.** +12,1 puntos frente a `lat4f_pi` (203 escenarios a favor, 73 en contra, p < 0,0001) y menos choques (10,8 % frente a 18,2 %, p < 0,0001).
- **P2 · ¿Alcanza al modelo a mano? Supera a `octava`, por el criterio escrito y con un pero.** +5,2 puntos (128 / 72, p < 0,0001). En choques, 10,8 % frente a 8,6 % (107 / 80, p = 0,057): no llega a "choca más" con p < 0,05, pero se queda cerca. Frente a `oct_sin` empata en maniobras (−0,6 puntos, p = 0,71) y choca más (10,8 % frente a 7,9 %, p = 0,013).
- **P3 · ¿Cuánto queda hasta conocer el vehículo?** 2,7 puntos (p = 0,021) y 4,6 puntos de choques (p < 0,0001).
- **Las semillas no coinciden:** 82,5 %, 86,4 % y 90,1 %. Frente a `octava`: +1,3 (empate, chocando el doble, 18,6 %), +5,2 y +8,9 puntos. La conclusión depende de la semilla más que en el experimento 23.
- **Imaginar al conducir sigue sin aportar:** `lat5f_plan` frente a `lat5f_pi`, semilla 1: −4,3 puntos (p = 0,0006).

**El error del filtro es el mismo que en el experimento 24** (0,100 de media; 0,224 en la distancia entre ejes), pero ya no arrastra al modelo: por tercios de error, de menos a más, completa 88,3 %, 89,7 % y 81,3 % (en el experimento 24: 92,5 %, 76,8 % y 53,6 %).

**Por tipo de escenario** (nuevo / `lat4f_pi` / `octava` / `oct_sin` / `lat4_pi` con el real): `id` 82,5 / 73,8 / 80,0 / 85,8 / 89,6 %; `ood_geometry` 92,9 / 88,7 / 93,7 / 98,3 / 97,9 %; `ood_dynamics` 82,6 / 65,6 / 70,1 / 80,8 / 75,9 %; `ood_joint` 87,7 / 89,8 / 89,0 / 92,8 / 92,4 %; `feasibility_edge` 87,5 / 27,1 / 61,5 / 63,5 / 84,4 %. Con vehículos no vistos mejora incluso al modelo que recibe el vehículo real; en los escenarios al límite pasa del 27 % al 88 %, pero chocando en el 19,5 %.

**Por condición** (nuevo / `octava` / `oct_sin`): `mj0` 88,1 / 89,9 / 90,9 %; `mj1` 88,3 / 88,8 / 90,9 %; `mj2` 84,5 / 73,6 / 83,1 %; `mj1s` 92,6 / 92,7 / 92,0 %. La ventaja sobre `octava` sale del terreno difícil (`mj2`); en los demás van a la par, con más choques del modelo latente (9–12 % frente a 2–5 %).

## Confirmación en `eval_set_v6` (fijada el 2 dic 2026, antes de generarlo y lanzarla)

Como P2 salió "supera" frente a `octava`, se confirma una sola vez, como estaba escrito:

- **Examen nuevo:** `eval_set_v6`, generado como los anteriores (1 200 escenarios: 240 por familia, 200 al límite y 40 nominales; mitad de giros a izquierdas) con la semilla 2033, que no se ha usado. `mj1` y `mj2` juntas.
- **Modelo:** `lat5f_pi`, semilla 1 (la mediana de desarrollo), con el filtro. No se elige otra semilla con el examen delante.
- **Comparación que decide:** frente a `octava`, mismo criterio (al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05). Vista la cifra de choques de desarrollo (p = 0,057), el resultado puede ser "completa más pero choca más"; en ese caso no se confirma y se dirá así.
- **Se informa además, sin que decida nada:** frente a `oct_sin`, las otras dos semillas, `lat4f_pi` y `lat4_pi` (semilla 0).
- **No cambia por sí solo el mejor modelo del proyecto:** sigue entrenado y medido solo en MuJoCo, y el criterio de seguridad con el que se adoptó la octava ronda es más estricto que este.

### Resultado de la confirmación (2 dic 2026): no se confirma

`eval_set_v6` (semilla 2033; 1 200 escenarios, 1 064 posibles), `mj1` y `mj2` juntas (2 128 casos posibles):

| Modelo | Maniobras completadas | Escenarios con choque |
|---|---|---|
| `lat5f_pi`, semilla 1 (el fijado) | 85,4 % | 13,2 % |
| `lat5f_pi`, semilla 0 | 81,4 % | 20,4 % |
| `lat5f_pi`, semilla 2 | 91,0 % | 9,9 % |
| `octava` | 83,8 % | 8,2 % |
| `oct_sin` | 87,8 % | 7,7 % |
| `lat4f_pi` (experimento 24) | 73,1 % | 17,6 % |
| `lat4_pi` (recibe el vehículo real) | 88,4 % | 5,9 % |

- **La comparación que decide, frente a `octava`: empata en maniobras y choca más.** +1,6 puntos (183 escenarios a favor, 150 en contra, p = 0,079), que no se distinguen del azar, y choca en más escenarios (13,2 % frente a 8,2 %, 258 / 140, p < 0,0001). Es el caso que se dejó escrito como posible: **no se confirma.**
- **Frente a `oct_sin`:** no llega (−2,4 puntos, p = 0,005) y choca más.
- **Lo que sí se repite del desarrollo:** la mejora sobre el experimento 24 (+12,3 puntos, p < 0,0001, con menos choques) y la distancia al modelo que recibe el vehículo real (−3,1 puntos).
- **Lo que no se repite:** la ventaja de 5,2 puntos sobre `octava`. El modelo latente saca casi lo mismo que en desarrollo (85,4 % frente a 86,4 %); es `octava` la que sale mejor en este examen (83,8 % frente a 81,2 %).
- **Las semillas siguen sin coincidir:** 81,4 %, 85,4 % y 91,0 %. La 0 no llega a `octava` (−2,4, p = 0,006) y choca en el 20,4 %; la 2 la supera en maniobras (+7,1, p < 0,0001) y aun así choca algo más (9,9 % frente a 8,2 %, p = 0,037). En ninguna de las tres choca menos que `octava`.
- **Por terreno:** en el de campo (`mj1`) pierde frente a `octava` (87,3 % frente a 91,3 %, p = 0,0002; choques 10,1 % frente a 3,8 %); en el difícil (`mj2`) gana (83,5 % frente a 76,4 %, p < 0,0001), chocando también más (16,2 % frente a 12,7 %).
- **Por tipo de escenario** (nuevo / `octava` / `oct_sin`): `id` 89,0 / 87,6 / 90,9 %; `ood_geometry` 92,1 / 91,5 / 95,6 %; `ood_dynamics` 78,3 / 79,1 / 84,8 %; `ood_joint` 83,3 / 86,7 / 90,5 %; `feasibility_edge` 84,1 / 60,2 / 61,9 %. Con vehículos no vistos choca en el 20,8 % de los escenarios (`octava`, 6,2 %).

**Conclusión del experimento.** Entrenar con la estimación arregla la mayor parte del problema del experimento 24, y deja al modelo latente a la altura de la octava ronda en maniobras completadas sin conocer el vehículo. No la supera, y choca más: entre un 20 % y un 150 % más según la semilla. El resultado de desarrollo era optimista en la comparación con `octava`.

`eval_set_v6` queda usado con MuJoCo para esta pregunta.

## Uso

```bash
sbatch --job-name=lat25 --array=0-2 --export=ALL,TAREAS=cluster/tareas/lat25_entrenar.txt cluster/lote.sbatch
sbatch --job-name=lat25e --array=0-5 --export=ALL,TAREAS=cluster/tareas/lat25_dev.txt cluster/lote.sbatch
uv run python experiments/21_latente/analizar.py --tanda 5 --curva
# confirmación: examen nuevo y exámenes
sbatch --job-name=gen6 --array=0 --export=ALL,TAREAS=cluster/tareas/lat25_v6_gen.txt cluster/lote.sbatch
sbatch --job-name=lat25c --array=0-8 --export=ALL,TAREAS=cluster/tareas/lat25_conf.txt cluster/lote.sbatch
```

Los modelos quedan en `runs/latente25/seed_<n>/` y los exámenes en `runs/latente21/lat5f_*_s<n>/`.
