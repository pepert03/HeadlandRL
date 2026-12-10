# Experimento 29 · Un modelo del mundo con memoria: que identifique el vehículo él solo, sin el filtro escrito a mano

**Pregunta:** el modelo del mundo latente recibe los 4 parámetros del vehículo (batalla, giro máximo y las dos constantes de tiempo) de un filtro de partículas que usa las ecuaciones de la bicicleta escritas a mano. Si en su lugar ve cómo ha respondido el vehículo en las últimas decisiones, ¿conduce igual de bien sin el filtro?

**De dónde sale.** Vía 1 del análisis del 7 de diciembre de 2026 (qué queda escrito a mano en el modelo del mundo), pedida ese día con "Sí, prepara la vía 1". Es la pieza escrita a mano que más pesa.

## Qué se sabe antes de empezar (`dev_set_v2`, `mj1` y `mj2` juntas)

| Qué sabe el modelo del vehículo | Completa (choca) | De dónde sale |
|---|---|---|
| Los parámetros reales (`lat4_pi`, 3 semillas) | 89,1 / 86,1 / 89,1 % (6,2 / 8,2 / 10,3 %) | experimento 23; no se puede usar en un vehículo |
| El filtro, entrenado con él (`lat5f_pi`, 3 semillas) | 82,5 / **86,4** / 90,1 % (18,6 / **10,8** / 10,0 %) | experimento 25; la referencia |
| Nada, sin haber entrenado así (`lat4c_pi`) | 60,0–62,2 % (20,9–28,3 %) | experimento 24; cota injusta: el modelo se entrenó viendo los reales |
| Conjunto de 3 con el filtro, sin regla / con regla (`cp10` / `cp10_v4a`) | 93,1 % (8,9 %) / 91,8 % (6,1 %) | experimento 27 |

- **El modelo de hoy no tiene memoria:** cada decisión mira un solo instante. No puede deducir el vehículo de cómo ha ido respondiendo; por eso depende del filtro.
- **El filtro solo conoce lo que tiene escrito:** sus ecuaciones y los efectos de la dinámica no modelada del simulador propio. El agarre y la pendiente de MuJoCo no están en él.

## Qué se construye (fijado el 7 dic 2026, antes de lanzar)

Lo mismo que el experimento 25 (modelo pequeño, segunda tanda, biblioteca `joint_c6_v1`, 3 semillas, 5,3 horas, modelo del final) con **una sola diferencia: de dónde saca el modelo el vehículo** (`tdmpc.py`, opción `mem`).

- **Los 4 parámetros del vehículo se tapan:** en la observación valen siempre 0,5. Ni reales ni estimados.
- **A cambio, el codificador recibe una memoria de las últimas 32 decisiones (16 s).** De cada decisión guarda lo que midieron los sensores en sus 5 pasos de simulador: cuánto avanzó y se desvió el vehículo, cuánto giró, su velocidad y el ángulo de las ruedas; además, la orden que se dio y la marcha. Es la misma información que usa el filtro, sin ninguna ecuación.
- **Una red recurrente pequeña (GRU, 64) resume la memoria en 32 números,** que entran al codificador junto a la observación. La dinámica latente, la recompensa, el valor y la política no cambian: imaginar no necesita la memoria.
- **Al empezar el episodio la memoria está vacía.** El filtro tampoco sabe nada en ese momento.

| Variante | Qué es | Etiquetas del vehículo |
|---|---|---|
| `mem` | la memoria se aprende solo con las pérdidas del modelo del mundo | ninguna |
| `aux` | además, una salida auxiliar predice los 4 parámetros reales a partir de la memoria (peso 1) | solo al entrenar, en simulación; al conducir no se usan |
| `ciego` | sin memoria y sin vehículo (siempre 0,5), entrenado así | ninguna. Es el control: lo que se consigue sin saber nada |

**No interviene el filtro ni el modelo de bicicleta en ninguna de las tres.** Los 3 números del viñedo siguen saliendo del mapa.

## Con qué se compara

`dev_set_v2`, `mj1` y `mj2` juntas, McNemar exacto escenario a escenario. De cada variante, la cifra principal es la de la **semilla mediana** por maniobras completadas; se dan las tres. Criterio de siempre: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso.

- **Modelo con memoria:** la variante (`mem` o `aux`) cuya semilla mediana complete más; si la diferencia es menor de 1,5 puntos, `mem`, que no usa etiquetas.
- **P1 · ¿Sustituye la memoria al filtro?** (decide) Modelo con memoria, semilla mediana (`lat7m_pi` o `lat7a_pi`), frente a `lat5f_pi` semilla 1. **Sustituye** si no "no llega", no completa más de 2 puntos menos y no choca en más escenarios con p < 0,05. Se dice aparte si además supera.
- **P2 · ¿Es la memoria lo que aporta?** Modelo con memoria frente a `ciego` (`lat7c_pi`), semillas medianas, con el criterio de siempre.
- **P3 · ¿Cuánto queda hasta conocer el vehículo real?** Frente a `lat4_pi` semilla 0 (89,1 %). Descriptivo.
- **P4 · ¿Y los tres modelos juntos?** Los tres modelos con memoria, eligiendo como en el experimento 27 (imaginan 5 s, nota del más pesimista): `mm10` o `ma10`, frente a `cp10`; y con la regla de parar calculada con la cuenta fija del experimento 28 (no arranca por debajo de la nota que deja fuera al 0,7 % de sus episodios posibles; abandona por debajo de la nota mínima que deja fuera al 1,4 % de sus episodios completados), `_cal`, frente a `cp10_v4a`. Misma regla de "sustituye".
- **Candidato:** si el conjunto con regla sustituye a `cp10_v4a`, se confirma una sola vez en un examen nuevo (`eval_set_v9`, semilla 2036, 1 200 escenarios) frente a `cp10_v4a`, con la misma regla (decide), y frente a `octava` (se informa).
- **Se da además:** el error con que la salida auxiliar lee el vehículo de la memoria, al lado del error del filtro; el desglose por terreno y por tipo de escenario (sobre todo vehículo nuevo y `mj2`, donde el filtro ve peor); el tiempo por decisión; la curva de entrenamiento.
- **No hay más tandas.**

**Cautelas escritas antes de ver nada:**

- La memoria abarca 16 s y una maniobra larga dura más: lo anterior se pierde. El filtro acumula todo el episodio.
- `aux` usa los parámetros reales como etiqueta al entrenar. En un vehículo real esa etiqueta no existe: solo `mem` se podría reajustar con registros reales tal cual.
- `ciego` puede salir mejor que el 60–62 % del experimento 24, porque aquí se entrena sin ver el vehículo y aprende a conducir con prudencia. Si la memoria no supera a `ciego`, no es la memoria lo que aporta.
- Todo sigue medido solo en MuJoCo y con terrenos de la misma familia que los del entrenamiento. Examinarlo en una física que no ha visto es el paso siguiente (vía 4), no este experimento.
- Coste: 9 entrenamientos de 5,3 horas con 32 núcleos (los experimentos anteriores, 3).
- **A igual tiempo, las variantes no hacen las mismas actualizaciones.** En la prueba de funcionamiento (12 minutos), el modelo con memoria hizo 10 700 actualizaciones en los primeros 10 minutos, frente a 14 200 del experimento 25 en el mismo tramo (un 75 %): resumir la memoria cuesta. A cambio recoge más datos (278 000 pasos frente a 157 000), porque sus conductores no llevan filtro. El presupuesto que se iguala es el tiempo (5,3 horas), como siempre; con cada resultado se dan las actualizaciones y los pasos de cada variante.

**Prueba de funcionamiento (7 dic 2026, antes de fijar nada más):** en el CESGA, las 11 pruebas de `tests/test_latente.py`, un entrenamiento de 12 minutos con memoria y salida auxiliar, otro corto del modelo ciego y dos exámenes pequeños (un modelo solo y dos juntos). Todo funcionó. Tras ella solo se cambió cómo se calcula la memoria al aprender (una pasada por secuencia en lugar de cuatro), para no perder la mitad de las actualizaciones; el diseño y las reglas no se tocaron.

**Lanzado el 7 dic 2026** (pedido con "Sí, lánzalos"): entrenamientos `12424764_[0-8]` y exámenes `12424765_[0-10]`, encadenados.

## Uso

```bash
J=$(sbatch --parsable --job-name=lat29 --array=0-8 --export=ALL,TAREAS=cluster/tareas/lat29_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=lat29e --array=0-10 --export=ALL,TAREAS=cluster/tareas/lat29_dev.txt cluster/lote.sbatch
```

Los modelos quedan en `runs/latente29/<variante>/seed_<n>/` y los exámenes en `runs/conjunto29/`. Pruebas: `tests/test_latente.py`.

## Resultado en desarrollo (8 dic 2026)

**En una línea:** la memoria sustituye al filtro escrito a mano en los terrenos sin ruido de sensores (completa lo mismo o más y no choca más), pero **con ruido de sensores se viene abajo**. Confirmado en el examen nuevo (más abajo).

**Qué pasó en el CESGA.** 8 de los 9 entrenamientos acabaron bien. El de `aux`, semilla 1, se perdió a los 6 minutos por la caída de un nodo, y eso canceló los exámenes encadenados. El 8 de diciembre se relanzaron: los exámenes de los 8 modelos ya están; `aux` semilla 1 se está reentrenando desde cero (`12446590`) y sus dos exámenes (`lat7a_pi_s1` y `ma10`) esperan detrás.

`dev_set_v2`, `mj1` y `mj2` juntas (1 074 maniobras posibles):

| Modelo | Completa | Choca | Actualizaciones (miles) |
|---|---|---|---|
| `lat7m_pi` (memoria), semillas 0 / 1 / 2 | **89,1** / 84,4 / 89,6 % | **9,1** / 13,0 / 10,2 % | 278 / 332 / 345 |
| `lat7a_pi` (memoria con ayuda), semillas 0 / 2 | 88,4 / 82,9 % | 12,8 / 10,0 % | 323 / 290 |
| `lat7c_pi` (ciego), semillas 0 / 1 / 2 | **81,7** / 84,4 / 80,3 % | **13,8** / 10,9 / 14,1 % | 482 / 439 / 528 |
| `lat5f_pi` semilla 1 (filtro, referencia) | 86,4 % | 10,8 % | |
| `lat4_pi` semilla 0 (vehículo real) | 89,1 % | 6,2 % | |
| `mm10` (3 con memoria, sin regla) | 92,6 % | 7,6 % | |
| `cp10` (3 con filtro, sin regla) | 93,1 % | 8,9 % | |
| **`mm10_cal`** (3 con memoria, con regla) | **91,4 %** | **5,0 %** | |
| `cp10_v4a` (3 con filtro, con regla; referencia) | 91,8 % | 6,1 % | |
| `octava` | 81,2 % | 8,6 % | |

Todos los entrenamientos recogieron entre 5,9 y 6,0 millones de pasos en 5,2 horas.

- **Modelo con memoria: `mem`** (mediana 89,1 %, semilla 0). No depende de la semilla que falta: la mediana de `aux` no puede pasar de 88,4 %.
- **P1 · ¿Sustituye al filtro? Sí.** 89,1 % frente a 86,4 % (+2,7 puntos; 90 escenarios a favor y 61 en contra, p = 0,02) y no choca más (9,1 % frente a 10,8 %, p = 0,11).
- **P2 · ¿Usa la memoria? Sí.** Frente al ciego: +7,4 puntos (127 / 47, p < 0,0001) y menos choques (9,1 % frente a 13,8 %, p < 0,0001). El ciego, entrenado así, llega al 80–84 %: mucho más que la cota injusta del 60–62 %, como avisaba la cautela.
- **P3 · Frente a conocer el vehículo real (descripción):** completa lo mismo (89,1 % las dos; 62 / 62) pero choca más (9,1 % frente a 6,2 %, p = 0,004).
- **P4 · Los tres juntos:**
  - sin regla, `mm10` sustituye a `cp10`: 92,6 % frente a 93,1 % (35 / 41, p = 0,57) y 7,6 % de choques frente a 8,9 % (p = 0,16);
  - umbrales con la cuenta fija: no arranca por debajo de 5,55 y abandona por debajo de −4,63 (la cuenta optimista daba 91,4 % y 3,8 %);
  - con regla, **`mm10_cal` sustituye a `cp10_v4a`**: 91,4 % frente a 91,8 % (40 / 44, p = 0,74) y 5,0 % de choques frente a 6,1 % (38 / 51, p = 0,20). En los escenarios imposibles choca en el 11,9 % (`cp10_v4a`, 22,2 %).
- **Frente a `octava`** (descripción): `mm10_cal` completa 10,2 puntos más (137 / 27, p < 0,0001) y choca menos (5,0 % frente a 8,6 %, p = 0,0004).
- **Candidato: `mm10_cal`.** Se confirma una sola vez en `eval_set_v9` (semilla 2036), como estaba fijado: examen `12446784` y cuatro trabajos `12446785_[0-3]` (`mm10_cal`, `cp10_v4a` y `octava` en `mj1` y `mj2`).

### El punto débil: el ruido de sensores (`mj1s`)

| Modelo | `mj0` | `mj1` | `mj2` | `mj1s` (con ruido de sensores) |
|---|---|---|---|---|
| `lat7m_pi` semilla 0 | 90,5 (8,8) % | 91,1 (8,0) % | 87,2 (10,2) % | **83,1 (17,0) %** |
| `mm10` | 93,1 (7,5) % | 94,4 (6,3) % | 90,7 (8,8) % | **82,1 (18,7) %** |
| `mm10_cal` | 92,2 (5,2) % | 93,7 (3,7) % | 89,2 (6,3) % | **49,0 (4,2) %** |
| `lat5f_pi` semilla 1 | 88,1 (9,0) % | 88,3 (9,3) % | 84,5 (12,3) % | 92,6 (8,7) % |
| `cp10` | 94,6 (5,2) % | 95,9 (5,8) % | 90,3 (12,0) % | 95,2 (5,5) % |
| `cp10_v4a` | 93,5 (3,7) % | 94,2 (3,2) % | 89,4 (9,0) % | 93,3 (3,0) % |

- **Con ruido de sensores la memoria pierde unos 10 puntos y choca el doble; con la regla de parada, abandona la mitad de las maniobras.** Los modelos con filtro no lo notan.
- **Explicación probable (no comprobada):** la memoria se entrenó sin ruido de sensores y mira los pequeños avances de cada décima de segundo, que con ruido quedan tapados. Al filtro se le dice cuánto ruido hay.
- **La regla fijada no lo recoge** (decide con `mj1` y `mj2`), pero un vehículo real tiene ruido de sensores. Aunque la confirmación salga, **este modelo no se puede adoptar tal cual**: antes hay que entrenar la memoria con ruido de sensores, en otro experimento.

## Confirmación en `eval_set_v9` (8 dic 2026)

**En una línea:** confirmado. Los tres modelos con memoria y regla de parar (`mm10_cal`) sustituyen al modelo del experimento 27 sin usar el filtro escrito a mano: completan lo mismo y no chocan más.

El examen y los cuatro trabajos acabaron bien. `eval_set_v9` (semilla 2036; 1 200 escenarios, 1 071 posibles), `mj1` y `mj2` juntas (2 142 maniobras posibles de 2 400 episodios):

| Modelo | Completa | Choca | Choca en posibles / imposibles | `mj1` | `mj2` |
|---|---|---|---|---|---|
| **`mm10_cal`** (memoria) | **90,8 %** | **5,1 %** | 4,1 / 13,2 % | 93,7 (3,9) % | 87,8 (6,2) % |
| `cp10_v4a` (filtro, experimento 27) | 91,1 % | 6,1 % | 4,7 / 18,2 % | 93,1 (3,8) % | 89,2 (8,4) % |
| `octava` | 84,2 % | 7,9 % | 7,7 / 9,7 % | 90,8 (4,6) % | 77,5 (11,2) % |

- **Frente a `cp10_v4a` (decide): sustituye.** Completa 0,4 puntos menos (79 escenarios a favor y 87 en contra, p = 0,59; el margen era de 2 puntos) y no choca más (5,1 % frente a 6,1 %; 72 / 97, p = 0,06).
- **Frente a `octava` (se informa):** completa 6,6 puntos más (191 / 50, p < 0,0001) y choca menos (5,1 % frente a 7,9 %; 82 / 150, p < 0,0001).
- **La regla de parar:** no arranca en el 1,2 % de las maniobras posibles y en el 14,7 % de las imposibles; abandona en el 3,6 % y el 22,1 %. La de `cp10_v4a`: 1,2 y 18,6 %; 1,8 y 25,2 %.
- **Por tipo de escenario** (completa, con choques entre paréntesis; `mm10_cal` / `cp10_v4a` / `octava`):
  - dentro de distribución: 91,7 (4,4) / 94,0 (3,1) / 85,9 (7,7) %;
  - geometría nueva: 96,4 (2,1) / 97,5 (0,6) / 93,3 (4,2) %;
  - vehículo nuevo: 85,0 (7,1) / 82,8 (9,8) / 77,0 (7,3) %;
  - los dos: 92,7 (2,1) / 92,1 (3,8) / 90,2 (3,8) %;
  - al límite de lo posible: 83,9 (10,5) / 87,8 (14,0) / 61,7 (16,0) %.
- **`eval_set_v9` queda usado.** No se ha tocado nada después de verlo. El siguiente examen sin usar sería `eval_set_v10` (semilla 2037).

**Conclusión.** El modelo del mundo ya no necesita el filtro de partículas ni las ecuaciones de la bicicleta para saber qué vehículo conduce: lo saca de cómo ha respondido en sus últimas decisiones. **Pero el modelo adoptado no cambia**, por dos razones:
- con ruido de sensores (`mj1s`, en desarrollo) este modelo cae al 49 %, y un vehículo real tiene ruido;
- como desde el experimento 21, solo está medido en MuJoCo.

El paso que queda para esta vía es entrenar la memoria con ruido de sensores (experimento 31).

## Cierre de la variante `aux` (8 dic 2026)

El entrenamiento repetido de `aux`, semilla 1, acabó bien (321 000 actualizaciones, 6,0 millones de pasos), y con él sus dos exámenes. No cambia nada de lo anterior.

| Modelo | `mj1` y `mj2` juntas | `mj1s` (con ruido) |
|---|---|---|
| `lat7a_pi`, semillas 0 / 1 / 2 | 88,4 / **85,0** / 82,9 % (12,8 / 13,5 / 10,0 %) | 77,8 / 80,1 / 81,8 % (24,0 / 23,0 / 15,7 %) |
| `ma10` (3 con ayuda, sin regla) | 92,2 % (7,1 %) | 84,2 % (16,5 %) |
| `mm10` (3 sin ayuda, sin regla) | 92,6 % (7,6 %) | 82,1 % (18,7 %) |

- **El modelo con memoria sigue siendo `mem`:** la mediana de `aux` es 85,0 %, por debajo del 89,1 % de `mem`. Las etiquetas del vehículo no ayudan a conducir.
- **Los tres juntos, igual con ayuda que sin ella:** `ma10` 92,2 % frente a `mm10` 92,6 % (36 / 40, p = 0,73), mismos choques.
- **La salida auxiliar lee bien el vehículo sin ruido y mal con ruido** (error mediano en los 4 parámetros, normalizados): 0,05–0,06 en `mj1` y `mj2`, frente a 0,09–0,11 del filtro; con ruido de sensores sube a 0,14, y el filtro se queda en 0,08. Apunta a lo mismo que el punto débil de arriba: el ruido estropea lo que la memoria saca del movimiento.

