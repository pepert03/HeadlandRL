# Experimento 22 · El modelo latente a tamaño completo, con tarjeta gráfica

**Pregunta:** el modelo del mundo latente del experimento 21, con la red del tamaño del TD-MPC2 publicado (capas de 512 en vez de 128), ¿conduce mejor en MuJoCo que el pequeño, y alcanza al planificador con el modelo escrito a mano?

**De dónde sale.** El experimento 21 cerró con un "no llega" (70 % frente al 81–87 % de la octava ronda) y sin tercera tanda. Su modelo era pequeño por la instalación (torch solo para procesador). El 1 de diciembre se comprobó que la cuenta puede usar una A100 y se adaptó el entrenamiento. Entrenamiento pedido el 1 de diciembre de 2026.

## Qué se entrena (fijado el 1 dic 2026, antes de lanzar)

El mismo código que el experimento 21 (`experiments/21_latente/`), con los ajustes de su segunda tanda (decidir cada 0,5 s, dinámica residual, finales con peso 5) y solo dos diferencias:

- **Tamaño:** latente y capas de 512 (`--ancho 512`). Lo demás no cambia: 3 redes de valor, 256 muestras y 4 iteraciones al planificar, horizonte 3.
- **Dónde aprende:** en una A100 (`--dispositivo cuda`). Con ello hay 30 conductores en vez de 24 (26 planifican, 3 empiezan con demostraciones y 1 evalúa).

- **Presupuesto:** 3 semillas; cada una, un trabajo de 5,3 horas. Se examina el modelo del final.
- **Lo que se sabe de antemano:** planificar con la red grande cuesta 3–4 veces más por decisión, así que en esas 5,3 horas se recogerá alrededor de un tercio de los datos de la segunda tanda (unos 2 millones de decisiones frente a 6), con unas 3 veces más actualizaciones por dato. Se compara a igual tiempo de reloj, no a igual cantidad de datos.
- **Única ampliación admitida,** la misma regla del experimento 21: si en la curva del conductor de evaluación la última hora supera a la anterior en más de 3 puntos (media de las tres semillas), se alarga una vez con otro trabajo igual, en las tres semillas.
- **No hay segunda tanda** con otros ajustes dentro de este experimento.

## Con qué se compara

Conjunto de desarrollo `dev_set_v2` (537 posibles de 600), condiciones `mj0`, `mj1`, `mj2` y `mj1s`. Comparaciones escenario a escenario (McNemar exacto), juntando `mj1` y `mj2`, con la semilla mediana de cada modelo por maniobras completadas.

| Nombre | Qué es | Estado |
|---|---|---|
| `lat3_plan` | el modelo grande planificando | nuevo, 3 semillas |
| `lat3_pi` | su política sola | nuevo, las mismas 3 semillas |
| `lat2_plan`, `lat2_pi` | los del experimento 21, segunda tanda | ya medidos |
| `oct_sin`, `octava`, `ppo_mj` | los de los experimentos 20 y 21 | ya medidos |

El criterio es el mismo en las tres preguntas: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso. Se dice aparte si choca menos o más.

- **P1 · ¿Aporta el tamaño?** El mejor de `lat3_plan` y `lat3_pi` (por maniobras completadas de su semilla mediana) frente al mejor de `lat2_plan` y `lat2_pi`, que es `lat2_pi` (72,7 %).
- **P2 · ¿Alcanza al modelo a mano?** Ese mismo modelo frente a `octava` y frente a `oct_sin`.
- **P3 · ¿Aporta imaginar al conducir, ahora que el modelo es mayor?** `lat3_plan` frente a `lat3_pi`, misma semilla (la mediana de `lat3_plan`). En el experimento 21 salió que no.
- **Desglose por tipo de escenario** (`id`, `ood_geometry`, `ood_dynamics`, `ood_joint`): se da siempre, como descripción. En el experimento 21 el fallo estaba en los viñedos no vistos; se mira si cambia, sin regla de decisión.
- **Si P2 sale "supera",** se confirma una sola vez en `eval_set_v3` con `mj1` y `mj2` (no se ha usado con esta física) y el mismo criterio.

**Ventajas del modelo latente,** las mismas del experimento 21: se entrena en MuJoCo, recibe los parámetros reales del vehículo y cuenta con demostraciones.

## Resultado (1 dic 2026)

**En una línea:** el modelo grande no mejora al pequeño; a igual tiempo de reloj queda algo por debajo, y sigue lejos del planificador con el modelo escrito a mano.

Los tres entrenamientos acabaron bien (5 h 18 min cada uno) y los exámenes también. `dev_set_v2`, `mj1` y `mj2` juntas, maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Modelo | Semilla 0 | Semilla 1 | Semilla 2 | Mediana |
|---|---|---|---|---|
| `lat3_plan` (grande, planificando) | 64,1 % (25,6 %) | 62,3 % (27,4 %) | 62,2 % (24,1 %) | 62,3 % |
| `lat3_pi` (grande, política sola) | 66,3 % (19,4 %) | 68,8 % (19,6 %) | 71,1 % (16,8 %) | 68,8 % |
| `lat2_plan` (pequeño, planificando) | 70,9 % | 67,2 % | 69,7 % | 69,7 % (20,7 %) |
| `lat2_pi` (pequeño, política sola) | 73,5 % | 72,7 % | 72,3 % | 72,7 % (16,8 %) |
| `octava` / `oct_sin` | | | | 81,2 % (8,6 %) / 87,0 % (7,9 %) |

El mejor de los dos nuevos es `lat3_pi` (semilla mediana, la 1).

- **P1 · ¿Aporta el tamaño? No llega, y choca más.** `lat3_pi` frente a `lat2_pi`: −3,9 puntos (28 escenarios a favor, 70 en contra, p = 0,00003); choques 19,6 % frente a 16,8 % (p = 0,011).
- **P2 · ¿Alcanza al modelo a mano? No llega, y choca más.** Frente a `octava`, −12,4 puntos (p < 0,0001) y choques 19,6 % frente a 8,6 %; frente a `oct_sin`, −18,2 puntos y 19,6 % frente a 7,9 %. No se confirma nada en `eval_set_v3`, que sigue sin usarse con MuJoCo.
- **P3 · ¿Aporta imaginar al conducir? No.** `lat3_plan` frente a `lat3_pi`, semilla 1: −6,5 puntos (33 / 103, p < 0,0001) y más choques (27,4 % frente a 19,6 %). Planificar resta más que en el experimento 21 (allí −2,6).

**Desglose por tipo de escenario** (descriptivo, `lat3_pi` semilla 1):

| Tipo | `lat3_pi` | `lat2_pi` | `octava` | `oct_sin` |
|---|---|---|---|---|
| `id` (viñedos como los de entrenamiento) | 93,3 % | 92,9 % | 80,0 % | 85,8 % |
| `ood_geometry` (viñedos no vistos) | 46,2 % | 55,9 % | 93,7 % | 98,3 % |
| `ood_dynamics` (vehículos no vistos) | 76,3 % | 78,1 % | 70,1 % | 80,8 % |
| `ood_joint` (las dos cosas) | 48,7 % | 52,1 % | 89,0 % | 92,8 % |
| `feasibility_edge` (al límite de lo posible) | 82,3 % | 90,6 % | 61,5 % | 63,5 % |

- El patrón del experimento 21 se repite: en lo conocido el modelo latente supera al modelo a mano (+13,3 puntos frente a `octava`, +7,5 frente a `oct_sin`, y también en los escenarios al límite), y se hunde en viñedos no vistos (46 % frente a 94–98 %, con choques en el 41 %).
- El tamaño no arregla eso: la pérdida frente al pequeño está justo en los viñedos no vistos (−9,7 puntos, 1 / 24) y en los escenarios al límite (−8,3); en lo conocido y con vehículos no vistos no hay diferencia.

**Curva de entrenamiento** (conductor de evaluación, escenarios de entrenamiento): 87 %, 87 % y 86 % en la última hora (segunda tanda del experimento 21: 91–95 %). Datos recogidos: 1,65–1,68 millones de pasos frente a 5,9–6,1 (el 28 %, lo previsto), con 0,83–1,0 millones de actualizaciones frente a 0,52–0,55.

**Regla de ampliación: no se ha ampliado, pero la regla escrita admite dos lecturas y dan resultados distintos.**

- Con la última hora de la curva frente a la hora anterior (los últimos 60 minutos, como se midió "la última hora" para decidir la segunda tanda del experimento 21): 86,9 % frente a 84,9 %, +2,0 puntos. No procede.
- Con las horas de reloj completas (de la 4 a la 5 frente a de la 3 a la 4, como en la tabla de la curva): 86,9 % frente a 83,7 %, +3,3 puntos. Procedería.
- Cada tramo tiene unos 230 episodios por semilla, así que una diferencia de 2–3 puntos está dentro del ruido. La regla debió fijar el tramo exacto. Queda a decisión; una ampliación serían otras 16 horas de A100.

**Lectura** (posterior, no estaba fijada): a igual tiempo, la red grande recoge un 28 % de los datos y eso pesa más que su capacidad. El límite del modelo latente no parece el tamaño sino la variedad de viñedos con la que se entrena: memoriza mejor lo conocido y generaliza peor.

## Qué es exactamente lo que no generaliza (análisis posterior, 1 dic 2026)

No estaba fijado de antemano; es una descripción con los exámenes ya hechos. Los viñedos "no vistos" se salen del rango de entrenamiento en una o varias de tres cosas: calle más ancha (más de 3,2 m), cabecera más ancha (más de 10 m) o saltar 5–6 calles (en entrenamiento, 4 como mucho). Separando `ood_geometry` por cuál de ellas es (`mj1` y `mj2` juntas, maniobras posibles completadas y escenarios con choque):

| Qué se sale del rango | `lat3_pi` | `lat2_pi` | `oct_sin` |
|---|---|---|---|
| Solo la calle, más ancha (n = 44) | 93 % (2 %) | 98 % (2 %) | 95 % (5 %) |
| Solo la cabecera, más ancha (n = 34) | 91 % (6 %) | 100 % (6 %) | 100 % (3 %) |
| Solo el salto, 5–6 calles (n = 30) | 7 % (87 %) | 20 % (60 %) | 93 % (7 %) |
| Salta 5–6 calles, con lo que sea (n = 126) | 3 % (76 %) | 18 % (53 %) | 98 % (2 %) |
| Salta 4 o menos, con calle o cabecera fuera (n = 112) | 95 % (3 %) | 99 % (3 %) | 98 % (3 %) |

- **El fallo es uno solo: saltar más calles de las que ha practicado.** Con calles o cabeceras más anchas el modelo latente rinde como el planificador con el modelo a mano. En `ood_joint` pasa lo mismo (6 % con 5–6 calles, 86 % con 4 o menos).
- **Por qué ahí:** la meta queda más lejos que en cualquier maniobra de entrenamiento, así que la red recibe valores que nunca ha visto, y además el número de calles le llega recortado a 4 (`clip_privileged`). El planificador imagina con la geometría real y no depende de haberlo visto.
- El modelo grande es peor que el pequeño justo en ese grupo (3 % frente a 18 %).

## Uso

```bash
# CESGA: entrenar (3 semillas, una A100 y 32 núcleos cada una) y examinar
sbatch --job-name=lat22 --array=0-2 --export=ALL,ARGS="--tanda 2 --ancho 512 --raiz runs/latente22 --horas 5.3" cluster/latente_gpu.sbatch
sbatch --job-name=lat22e --array=0-5 --export=ALL,TAREAS=cluster/tareas/lat22_dev.txt cluster/lote.sbatch
uv run python experiments/21_latente/analizar.py --tanda 3 --curva
```

Los modelos quedan en `runs/latente22/seed_<n>/` y los exámenes en `runs/latente21/lat3_*_s<n>/<condición>/exam_dev_set_v2/`, junto a los del experimento 21.
