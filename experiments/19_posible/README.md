# Experimento 19 · Un modelo aprendido de qué maniobras son posibles

**Pregunta:** ¿deja de chocar el planificador con especialistas en los escenarios imposibles, sin perder maniobras en los posibles, si aprende a reconocer cuándo una maniobra no se puede hacer y solo ahí es prudente?

**De dónde sale.** Es la tercera de las tres vías pedidas el 28 de noviembre. En el experimento 17 la reserva con especialistas (`lar_lote`) completó entre 3 y 4,7 puntos más que la octava en un examen nuevo, pero no se adoptó: en los escenarios imposibles intenta la maniobra y choca (22 escenarios frente a 4 en `dev_borde_v1`, p = 0,0001). Exigir más acuerdo entre los vehículos imaginados (quórum de 4 de 5) quita esos choques, pero aplicado siempre cuesta 4,8 puntos, porque frena igual las maniobras difíciles que las imposibles.

## El modelo de lo posible (`posible.py`)

- **Qué es:** una red pequeña (dos capas de 32) que da la probabilidad de que exista una maniobra de 5 tramos o menos.
- **Entradas:** la geometría, que da el mapa (anchura de cabecera, separación entre calles, calles hasta el destino, ángulo del fin de calle), y el vehículo (batalla y giro máximo). Las longitudes van divididas por el radio de giro mínimo.
- **Con qué se entrena:** escenarios sorteados y la etiqueta que les pone el planificador clásico con búsqueda exhaustiva (`data/eval/posible_train_v1.json`, semilla 2040: 5 000 al límite y 1 600 de los cuatro regímenes normales). Nadie etiqueta a mano, pero es aprendizaje supervisado con etiquetas del simulador, no autosupervisado. No se usa ningún escenario de los exámenes ni de los conjuntos de desarrollo.
- **Al conducir:** el vehículo real no se conoce. En cada decisión se promedia la probabilidad sobre las partículas del filtro, cada una con su peso (`rollout.py`, `posible=<npz>`). Al arrancar el filtro solo tiene su distribución a priori; se afina en los primeros segundos de movimiento.
- **Qué hace el planificador con ella:**
  - **quórum** (`pos_uq`, `pos_q`): por debajo del umbral, un plan solo vale si acaba bien con `pos_q` de los 5 vehículos imaginados;
  - **veto** (`pos_uv`): por debajo del umbral no se intenta; si ya se movía, frena y espera parado.

## Parte A · El techo, sin ejecutar nada (`techo.py`, 28 nov 2026)

Con los resultados del experimento 17 se compone, escenario a escenario, lo que haría un planificador prudente solo en los escenarios marcados. Marcar con el oráculo (imposibles de verdad) da el techo; marcar con un prototipo del modelo (entrenado con las etiquetas de los exámenes anteriores, solo para esta exploración) y el vehículo real da una idea de lo alcanzable.

`dev_borde_v1`, `ambas` (375 posibles y 425 imposibles). `lar_lote`: 84,5 % de las posibles y 22 choques en imposibles; octava: 73,9 % y 4.

| Dónde es prudente | Modo | Posibles completadas | Choques en imposibles |
|---|---|---|---|
| Oráculo | quórum | 84,5 % | 10 |
| Oráculo | veto | 84,5 % | 0 |
| Prototipo, umbral 0,3 | quórum | 84,3 % | 11 |
| Prototipo, umbral 0,3 | veto | 83,5 % | 8 |
| Prototipo, umbral 0,5 | quórum | 82,1 % | 9 |
| Prototipo, umbral 0,5 | veto | 80,5 % | 2 |

En `dev_set_v2` (`ambas`) el coste del prototipo es de 0 a 0,7 puntos según el umbral.

- **Hay margen:** sabiendo qué escenarios son imposibles, el defecto desaparece sin perder ni una maniobra.
- **El prototipo acierta el 92,8 % de los casos al límite** con el vehículo real, y con eso quita entre la mitad y casi todos los choques a cambio de 0 a 4 puntos en los casos al límite.
- **Lo que este techo no dice:** al conducir el vehículo se estima, y al arrancar apenas se sabe nada de él. Eso es lo que miden las variantes.

## Parte B · Variantes (fijado el 28 nov 2026, antes de lanzar)

Cada una es `lar_lote` con el modelo de lo posible:

| Variante | Opciones | Qué hace |
|---|---|---|
| `pos_q` | `pos_uq=0.5:pos_q=4` | Quórum de 4 de 5 donde la probabilidad queda por debajo de 0,5 |
| `pos_qv` | `pos_uq=0.5:pos_q=4:pos_uv=0.2` | Lo mismo, y por debajo de 0,2 no se intenta |
| `pos_v` | `pos_uv=0.5` | Por debajo de 0,5 no se intenta |

**Reglas** (las de la segunda parte del experimento 17, sin cambios):

- **Conjuntos:** `dev_borde_v1` (375 posibles y 425 imposibles) y `dev_set_v2`, condiciones `base` y `ambas`.
- Una variante vale si:
  - **quita el defecto:** en los imposibles de `dev_borde_v1` con `ambas` choca en menos escenarios que `lar_lote` con p < 0,05 y no en más que la octava con p < 0,05 (McNemar exacto);
  - **no cuesta maniobras:** en `dev_set_v2`, la media de `base` y `ambas` no baja más de 1 punto respecto a `lar_lote`.
- **Se elige** la de más maniobras en `dev_set_v2`; a menos de 0,5 puntos, la primera de la tabla.
- **Si ninguna vale:** resultado negativo, sin tocar ningún examen.
- **Se informa también** de las maniobras posibles completadas en `dev_borde_v1` y de la probabilidad media que da el modelo a posibles e imposibles al final del episodio.

### Resultado de la parte B (28 nov 2026; `analizar.py`): ninguna variante vale, por poco

**El modelo entrenado.** 6 600 escenarios etiquetados (60 % posibles), ninguno de los exámenes ni de los conjuntos de desarrollo. Con el vehículo real acierta el 92,5 % de los casos al límite (`dev_borde_v1`) y el 98,2 % de `dev_set_v2`.

| Modelo | Imposibles con choque (`dev_borde_v1`, `ambas`) | Frente a `lar_lote` (p) | Frente a la octava (p) | Posibles completadas en `dev_borde_v1` (`ambas` / `base`) | `dev_set_v2` (media) |
|---|---|---|---|---|---|
| `octava` | 4 | | | 73,9 / 77,3 % | 92,3 % |
| `lar_lote` | 22 | | | 84,5 / 89,9 % | 96,3 % |
| `pos_q` (quórum bajo 0,5) | 13 | 3 / 12 (0,035) | 12 / 3 (0,035) | 82,7 / 88,8 % | 95,7 % |
| `pos_qv` (quórum bajo 0,5, veto bajo 0,2) | 13 | 3 / 12 (0,035) | 12 / 3 (0,035) | 81,9 / 85,6 % | 95,4 % |
| `pos_v` (veto bajo 0,5) | **8** | 0 / 14 (0,0001) | 8 / 4 (0,39) | 78,4 / 79,5 % | 94,3 % |

Frente a otro modelo: escenarios imposibles en los que solo choca la variante / solo el otro.

- **`pos_v` quita el defecto** (8 choques en imposibles frente a 22, sin ninguno nuevo; no se distingue de la octava), **pero cuesta 2,0 puntos** en `dev_set_v2` y se admitía 1. Aun así queda 2,0 puntos por encima de la octava.
- **`pos_q` y `pos_qv` cuestan poco** (0,6 y 0,9 puntos) **pero no bastan:** bajan los choques a 13, que siguen siendo más que los de la octava (p = 0,035).
- **Veredicto según lo fijado: resultado negativo. Ningún examen se toca.**
- **El modelo distingue bien mientras conduce:** al final del episodio da de media 0,85 a las maniobras posibles y 0,29–0,33 a las imposibles. Con el veto bajo 0,5 deja de intentar el 76 % de las decisiones en los imposibles y el 10 % en los posibles.
- **Lo que se ve:** entre el quórum (barato, insuficiente) y el veto bajo 0,5 (suficiente, caro) hay un compromiso que estas tres variantes no cubren.

### Segunda tanda (fijada el 28 nov 2026, antes de lanzar): el veto con umbrales intermedios

| Variante | Opciones | Qué hace |
|---|---|---|
| `pos_v4` | `pos_uv=0.4` | Por debajo de 0,4 no se intenta |
| `pos_v3` | `pos_uv=0.3` | Por debajo de 0,3 no se intenta |
| `pos_qv3` | `pos_uq=0.5:pos_q=4:pos_uv=0.3` | Quórum de 4 de 5 bajo 0,5, y por debajo de 0,3 no se intenta |

Mismos conjuntos, mismas reglas y mismo orden de preferencia (el de la tabla). **Aviso:** es la segunda vez que se eligen umbrales con estos conjuntos de desarrollo, así que lo que salga aquí puede estar ajustado a ellos. Por eso la confirmación en el examen nuevo es la que decide, y si esta tanda tampoco da una variante válida no habrá tercera.

### Resultado de la segunda tanda (28 nov 2026): `pos_v3` vale y pasa al examen

| Modelo | Imposibles con choque (`dev_borde_v1`, `ambas`) | Frente a `lar_lote` (p) | Frente a la octava (p) | Posibles completadas en `dev_borde_v1` (`ambas` / `base`) | `dev_set_v2` (media) |
|---|---|---|---|---|---|
| `pos_v4` (veto bajo 0,4) | 9 | 0 / 13 (0,0002) | 9 / 4 (0,27) | 80,3 / 82,1 % | 94,7 % |
| `pos_v3` (veto bajo 0,3) | **10** | 0 / 12 (0,0005) | 10 / 4 (0,18) | 82,1 / 83,7 % | **95,5 %** |
| `pos_qv3` (quórum bajo 0,5, veto bajo 0,3) | 10 | 2 / 14 (0,004) | 10 / 4 (0,18) | 81,3 / 83,7 % | 95,2 % |

- **`pos_v3` cumple las dos reglas:** quita el defecto (10 choques en imposibles frente a 22, sin ninguno nuevo; no se distingue de la octava) y cuesta 0,8 puntos en `dev_set_v2` (se admitía 1). Queda 3,2 puntos por encima de la octava.
- **`pos_v4` y `pos_qv3` quitan el defecto pero cuestan 1,6 y 1,1 puntos.**
- **Elegida: `pos_v3`. Pasa al examen `eval_set_v5`.**
- **Lo que cuesta de verdad está en los casos al límite:** en `dev_borde_v1` completa el 82,1 % de las posibles con `ambas` (84,5 % sin el modelo) y el 83,7 % con `base` (89,9 %). Renuncia al 4 % de las decisiones en maniobras que sí eran posibles.
- **Cautela:** el umbral 0,3 se ha elegido en la segunda pasada por los mismos conjuntos, y cumple la regla del coste por 0,2 puntos. El examen nuevo decide.

## Confirmación en un examen nuevo (fijada el 28 nov 2026)

- **Examen:** `eval_set_v5`, generado como `eval_set_v4` con la semilla 2032 (1 200 escenarios). Era el previsto en el experimento 17 y no llegó a generarse.
- **Una sola vez y solo la elegida,** frente a la octava, en `base` y `ambas` (secundarias: `nivel0`, `nivel1`, `sensores`, `reservada`).
- **"Completa más":** al menos 1,5 puntos más en `base` o en `ambas` con p < 0,05, sin perder más de 1 punto en la otra.
- **"No choca más":** en las dos, el límite superior del 95 % de la diferencia de escenarios con choque por debajo de 1 punto.
- **Si cumple las dos,** pasa a ser el mejor modelo (novena ronda).

## Resultado de la confirmación (28 nov 2026; `analizar.py --confirmar pos_v3`): completa más, pero no cumple "no choca más"

`eval_set_v5`: 1 200 escenarios nuevos (semilla 2032), 1 080 posibles. `pos_v3` frente a la octava ronda, único uso de este examen:

| Condición | `octava` | `pos_v3` | Diferencia | Solo acierta `pos_v3` / solo la octava (p) | Choques, octava → `pos_v3` | Solo choca `pos_v3` / solo la octava | Límite del 95 % |
|---|---|---|---|---|---|---|---|
| **`base`** | 91,8 % | **95,2 %** | **+3,4** | 44 / 7 (< 0,0001) | 0,2 → 0,1 % | 0 / 2 | +0,06 |
| **`ambas`** | 89,4 % | **93,4 %** | **+4,0** | 53 / 10 (< 0,0001) | 1,7 → 2,0 % | 17 / 13 | **+1,23** |
| `nivel0` | 95,6 % | 98,1 % | +2,5 | 32 / 5 (< 0,0001) | 0,4 → 0,2 % | 2 / 5 | +0,18 |
| `nivel1` | 86,1 % | 90,1 % | +4,0 | 52 / 9 (< 0,0001) | 0,1 → 0,0 % | 0 / 1 | +0,08 |
| `sensores` | 90,3 % | 94,1 % | +3,8 | 49 / 8 (< 0,0001) | 1,0 → 1,0 % | 8 / 8 | +0,65 |
| `reservada` | 89,0 % | 94,2 % | +5,2 | 66 / 10 (< 0,0001) | 1,2 → 1,2 % | 11 / 10 | +0,83 |

- **"Completa más": sí,** entre 2,5 y 5,2 puntos en las seis condiciones.
- **"No choca más": no.** En `ambas` choca en 24 escenarios frente a 20 (17 nuevos y 13 menos, p = 0,59) y el límite superior del 95 % es +1,23 puntos; el margen era 1.
- **Veredicto según lo fijado: no se adopta.** La octava ronda sigue siendo el mejor modelo.
- **El defecto de los escenarios imposibles ya no aparece** (descriptivo):

  | Escenarios | Solo choca `pos_v3` / solo la octava, `ambas` | En las seis condiciones |
  |---|---|---|
  | Imposibles (120) | 4 / 4 | 11 / 7 (p = 0,48) |
  | Posibles (1 080) | 13 / 9 (p = 0,52) | 27 / 32 (p = 0,60) |
  | Todos | 17 / 13 (p = 0,59) | 38 / 39 |

  En el experimento 17, `lar_lote` chocaba de más en los imposibles (16 / 5 en las seis condiciones, p = 0,03). Aquí, en `ambas`, choca en 5 de los 120 imposibles, igual que la octava. En el conjunto de las seis condiciones choca lo mismo que la octava (38 / 39; límite +0,22).
- **Por qué no cumple aun así.** El criterio pide demostrar, en `ambas` por separado, que no choca más de 1 punto de más. Con 1 200 escenarios y unos 30 en los que uno choca y el otro no, eso solo se cumple si la variante choca en los mismos o en menos; 4 escenarios de diferencia, que no se distinguen del azar, bastan para no cumplirlo. Le pasó lo mismo a `lar_lote` (+1,25).
- **El veto actúa donde debe:** renuncia en el 50 % de las decisiones de los escenarios imposibles y en el 0,9 % de las de los posibles. Se queda parado menos que la octava (9,3 % del tiempo frente a 13,8 %) y decide algo más rápido (250 y 287 ms frente a 290 y 325).
- **Qué queda por decidir** (no es una decisión técnica): si el criterio de seguridad debe exigirse en `ambas` por separado con este tamaño de examen, o medirse con más escenarios. Cambiarlo ahora, con el resultado delante, no sería limpio; si se cambia, haría falta otro examen.

## Uso

```bash
uv run python experiments/19_posible/techo.py --modelo runs/posible19/prototipo.npz   # parte A, no ejecuta nada

# CESGA: escenarios etiquetados y modelo; después, las tres variantes en los dos conjuntos de desarrollo
J=$(sbatch --parsable --job-name=p19_ent --array=0 --cpus-per-task=64 --export=ALL,TAREAS=cluster/tareas/pos19_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=p19 --array=0-11 --export=ALL,TAREAS=cluster/tareas/pos19_dev.txt cluster/lote.sbatch
uv run python experiments/19_posible/analizar.py
```

Los resultados quedan en `runs/posible19/<variante>/<condición>/exam_<conjunto>/`.
