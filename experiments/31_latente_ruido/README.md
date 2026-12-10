# Experimento 31 · La memoria del modelo del mundo, entrenada con ruido de sensores

**Pregunta:** el modelo del mundo con memoria (experimento 29) sustituye al filtro escrito a mano, pero se viene abajo cuando los sensores tienen ruido. Si se entrena con ruido de sensores, ¿aguanta el ruido sin perder lo que ya hacía sin él?

**De dónde sale.** Es el paso que dejó pendiente el experimento 29 (8 dic 2026) para poder plantearse adoptar su modelo. Pedido ese día con "Mientras tanto, prepara el experimento con ruido de sensores".

## Qué se sabe antes de empezar (`dev_set_v2`, maniobras completadas y, entre paréntesis, choques)

| Modelo | ¿Memoria? | `mj1` (sin ruido) | `mj1s` (con ruido) |
|---|---|---|---|
| `lat7m_pi` (memoria, experimento 29), semillas 0 / 1 / 2 | sí | 91,1 / 84,0 / 92,9 % (8,0 / 11,8 / 8,8 %) | **83,1 / 81,2 / 77,3 %** (17,0 / 20,5 / 23,7 %) |
| `lat7c_pi` (ciego, experimento 29), semillas 0 / 1 / 2 | no | 83,2 / 86,0 / 82,7 % (12,2 / 8,7 / 11,2 %) | 82,5 / 87,5 / 82,3 % (14,8 / 9,3 / 12,3 %) |
| `lat4_pi` semilla 0 (vehículo real) | no | 91,1 % (4,2 %) | 91,2 % (5,7 %) |
| `lat5f_pi` semilla 1 (filtro) | no | 88,3 % (9,3 %) | 92,6 % (8,7 %) |
| `mm10` (3 con memoria, sin regla) | sí | 94,4 % (6,3 %) | **82,1 %** (18,7 %) |
| `mm10_cal` (3 con memoria, con regla) | sí | 93,7 % (3,7 %) | **49,0 %** (4,2 %) |
| `cp10_v4a` (3 con filtro, con regla; experimento 27) | no | 94,2 % (3,2 %) | 93,3 % (3,0 %) |

- **El ruido entra por la memoria.** Los modelos sin memoria, entrenados igual y también sin ruido, no lo notan. Los que tienen memoria pierden entre 3 y 16 puntos y chocan el doble. Mirado el 8 dic con los exámenes del experimento 29; no es una prueba, pero señala dónde está el problema.
- **Por qué es verosímil.** La memoria mira cuánto avanzó el vehículo en cada décima de segundo: como mucho 8 cm. El ruido de posición es de 2 cm por medida, así que la diferencia entre dos medidas baila unos 3 cm. Un modelo que nunca vio ese baile se lo cree.
- **Por qué la regla de parar abandona la mitad.** La nota con que el modelo se ve a sí mismo se hunde a mitad de maniobra. En las maniobras que `mm10` completa, la nota mínima tiene de mediana 26,9 sin ruido y −0,4 con ruido; la regla abandona por debajo de −4,6. Al empezar (memoria vacía) la nota no cambia: 31,5 y 31,6.
- **El ruido de los exámenes:** blanco, independiente en cada medida. Nivel 1: 2 cm en posición, 0,3° en rumbo, 0,02 m/s en velocidad y 0,3° en el ángulo de las ruedas (`NOMINAL_SENSOR`, `envs/reservada.py`).

## Qué se construye (fijado el 8 dic 2026, antes de lanzar)

Lo mismo que la variante `mem` del experimento 29 (memoria de 32 decisiones, sin etiquetas del vehículo, modelo pequeño, segunda tanda, biblioteca `joint_c6_v1`, 3 semillas, 5,3 horas, modelo del final) con **una sola diferencia: se entrena con ruido de sensores.**

- **El nivel de ruido se sortea en cada episodio entre 0 y 2** (0 = sin ruido; 1 = el del examen; 2 = el doble). Así ve episodios limpios y ruidosos, y no aprende un nivel concreto.
- **Al modelo no se le dice cuánto ruido hay.** Tiene que notarlo él. Al filtro del experimento 27 sí se le dice.
- **Nada más cambia:** ni la red, ni la memoria, ni lo que recibe. No se añade ningún filtrado escrito a mano.
- **En el código:** `sensor_rango` en el simulador (`HeadlandTurnEnv`) y en `configs/train_lat_mj_c6s.yaml`. Sin él, todo se comporta como antes. Los exámenes lo anulan y ponen el nivel que toca.

| Nombre | Qué es |
|---|---|
| `lat9s_pi` (semillas 0–2) | cada modelo solo, con su política |
| `ss10` | los 3 juntos, como en el experimento 27 (imaginan 5 s, nota del más pesimista), sin regla de parar |
| `ss10_cal` | `ss10` con la regla de parar |

No interviene el filtro ni el modelo de bicicleta. Los 3 números del viñedo siguen saliendo del mapa (el experimento 30 mira eso aparte).

## Reglas (fijadas el 8 dic 2026, antes de lanzar)

- **Cómo se mide:** `dev_set_v2` (600 escenarios, 537 posibles), escenario a escenario (McNemar exacto). **Dos bloques, cada uno por separado:**
  - **sin ruido:** `mj1` y `mj2` juntas (1 074 maniobras posibles), como en los experimentos 23–29;
  - **con ruido:** `mj1s` (537 maniobras posibles).
- **"Sustituye"** (como en el experimento 29): no completa menos con p < 0,05, no queda más de 2 puntos por debajo y no choca más con p < 0,05.
- **Qué modelo representa a los tres:** la semilla mediana en maniobras completadas, sumando `mj1`, `mj2` y `mj1s`. Se dan las tres.
- **P1 · ¿Aguanta el ruido la memoria?** Dos comparaciones del modelo solo:
  - consigo mismo, mismos escenarios con y sin ruido (`mj1s` frente a `mj1`): **aguanta** si con ruido "sustituye" a sin ruido;
  - frente a `lat7m_pi` semilla 0 (experimento 29) en `mj1s`, con el criterio de siempre (supera: al menos 1,5 puntos más con p < 0,05 y sin chocar más con p < 0,05).
- **P2 · ¿Cuesta algo sin ruido?** Frente a `lat7m_pi` semilla 0 en el bloque sin ruido. No cuesta si "sustituye".
- **P3 · ¿Sirve como modelo completo? (decide)** `ss10_cal` frente a `cp10_v4a`. **Tiene que "sustituir" en los dos bloques.**
  - **La regla de parar** se calcula con la cuenta fija del experimento 28 sobre `ss10`: no arranca por debajo de la nota que deja fuera al 0,7 % de sus episodios posibles; abandona por debajo de la nota mínima que deja fuera al 1,4 % de sus episodios completados.
  - **Un cambio, decidido antes de ver nada:** la cuenta se hace con `mj1`, `mj2` y `mj1s` juntas (hasta ahora, solo `mj1` y `mj2`), porque este modelo tiene que funcionar en las tres.
- **Candidato:** si P3 sale, `ss10_cal` se confirma una sola vez en un examen nuevo (`eval_set_v10`, semilla 2037, 1 200 escenarios), en `mj1`, `mj2` y `mj1s`:
  - frente a `cp10_v4a`, con la misma regla en los dos bloques (decide);
  - frente a `octava` (se informa).
- **Se da además, como descripción:**
  - `ss10` frente a `cp10` (sin regla) en los dos bloques;
  - el terreno firme (`mj0`) y el doble de ruido (`mj1s2`, en el borde de lo entrenado), con `cp10`, `cp10_v4a`, `lat5f_pi`, `lat7m_pi` y `mm10` al lado;
  - la nota mínima con y sin ruido, que es lo que hundía la regla de parar;
  - actualizaciones y pasos de cada entrenamiento, tiempo por decisión y desglose por tipo de escenario.
- **Si P3 no sale,** se dice en qué bloque falla y la conclusión es que esta receta no basta. **No hay más tandas.**
- **Adoptar:** aunque se confirme, `octava` sigue siendo el modelo adoptado mientras nada de esto esté medido fuera de MuJoCo.

## Cautelas (escritas antes de lanzar)

- **El ruido es blanco:** cada medida se equivoca por su cuenta. El error de un GNSS de verdad dura segundos (deriva, saltos, retardo). Eso existe en el simulador propio (condiciones `gps`), no aquí, y queda fuera de este experimento.
- **Solo se examina dentro de lo entrenado:** niveles 0, 1 y 2, y se entrena entre 0 y 2. Nada dice de más ruido.
- **La comparación con el filtro no es pareja en un punto:** al filtro se le dice cuánto ruido hay y a la memoria no. Va en contra de la memoria.
- **Las políticas de demostración** con que arranca el entrenamiento no se entrenaron con ruido. Son las mismas del experimento 29.
- **La curva de entrenamiento no se compara con la del experimento 29:** aquí los episodios de control llevan ruido.
- **El presupuesto es el mismo tiempo** (5,3 horas); se dan actualizaciones y pasos.
- **Solo MuJoCo** y una sola familia de terrenos, como desde el experimento 21.
- **Los 3 números del viñedo y la posición respecto al destino** siguen saliendo del mapa y de la localización.
- **Coste:** 3 entrenamientos de 5,3 horas con 32 núcleos y sus exámenes.

## Estado (9 dic 2026): terminado y confirmado en `eval_set_v10` (resultado al final)

- Código, configuración, tareas y pruebas escritos. La prueba nueva del simulador pasa en el portátil (`tests/test_robustez.py`).
- **Prueba de funcionamiento, `12450442`: funciona todo** (16 minutos).
  - las 14 comprobaciones de `tests/test_latente.py` y las 2 del ruido de sensores pasan en el CESGA;
  - el entrenamiento de 12 minutos y los tres exámenes pequeños (un modelo solo con ruido y con el doble de ruido, y dos juntos) acaban bien;
  - en 10 minutos hace 8 270 actualizaciones y recoge 271 694 pasos; memoria usada, 5,8 GB;
  - con 12 minutos de entrenamiento completa el 2–8 % de las maniobras con ruido: solo sirve para ver que todo corre.
- **Comprobado que el ruido llega a los datos de entrenamiento.** El vaivén lateral que ve la memoria en cada décima de segundo es, por episodio, de 0 a 6 cm (mediana 2,9 cm) en este experimento, tanto en la prueba como en los entrenamientos ya en marcha. En un entrenamiento sin ruido (experimento 30) es de 0,02 cm. Cuadra con un nivel sorteado entre 0 y 2.
- **Lanzado el 8 dic** (pedido con "Sí, tras la prueba"): entrenamientos `12450513_[0-2]`, encadenados a la prueba (arrancaron a las 20:40), y exámenes `12450514_[0-6]`, encadenados a los entrenamientos.
- **Cortados el 9 dic a las 00:39 y reanudados.** La cuenta del CESGA alcanzó su cuota de número de ficheros (300 000) y los tres entrenamientos murieron a la vez, a las 3,84 horas de 5,3 (los exámenes se cancelaron solos). No es un fallo del modelo.
  - Último punto guardado: 00:25, a las 3,75 horas, con 216 252 / 191 570 / 225 248 actualizaciones y 4,3–4,4 millones de pasos.
  - Para liberar ficheros se empaquetaron los episodios de los entrenamientos ya terminados (experimentos 21 a 30) en un `datos.tar` por entrenamiento (`cluster/empaquetar_datos.sh`, trabajo `12452701`); no se borró información.
  - Reanudados desde ese punto por las 1,55 horas que faltaban (`cluster/tareas/lat31_reanudar.txt`, con `--demo 0` para no repetir las demostraciones del principio): entrenamientos `12452704_[0-2]` y exámenes `12452705_[0-6]`.
  - **Cautela añadida:** estos entrenamientos tienen un corte en medio. Se repiten los 14 minutos de aprendizaje entre el punto guardado y el corte, los conductores arrancan de nuevo y la cuenta de pasos deja fuera los recogidos en esos 14 minutos (en torno al 5 %). El tiempo total de aprendizaje sigue siendo 5,3 horas. Los modelos del experimento 29 con los que se compara no tuvieron corte.
- **El código nuevo está en una copia aparte en el CESGA** (`$STORE/HeadlandRL/tmp31`), para no cambiar los ficheros que usan los experimentos 29 y 30. Cuando acaben, se sincroniza la carpeta principal y se borran las copias.
- **Terminados el 9 dic a las 02:31** (los tres entrenamientos, 5,27 horas de aprendizaje cada uno) y examinados (`12452705_[0-6]`). El conjunto con regla, `12453332`. Resultado, más abajo.

## Uso

```bash
# prueba de funcionamiento (unos 25 minutos)
sbatch --job-name=lat31p --time=01:00:00 --export=ALL,TAREAS=cluster/tareas/lat31_prueba.txt cluster/lote.sbatch
# entrenamientos y exámenes de desarrollo, encadenados
J=$(sbatch --parsable --job-name=lat31 --array=0-2 --export=ALL,TAREAS=cluster/tareas/lat31_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=lat31e --array=0-6 --export=ALL,TAREAS=cluster/tareas/lat31_dev.txt cluster/lote.sbatch
```

Los modelos quedan en `runs/latente31/seed_<n>/` y los exámenes en `runs/conjunto31/`. La regla de parar (`ss10_cal`) y la confirmación se lanzan después, con los umbrales calculados.

## Resultado en desarrollo (9 dic 2026)

**En una línea:** entrenada con ruido de sensores, la memoria deja de venirse abajo con ruido y no pierde nada sin él. Los tres modelos juntos con la regla de parar (`ss10_cal`) sustituyen al modelo con filtro del experimento 27 en los dos bloques: **candidato**, y confirmado después en el examen nuevo (más abajo). Punto débil: en las maniobras imposibles se para menos y choca más.

`dev_set_v2`, maniobras completadas y, entre paréntesis, choques:

| Modelo | `mj0` | `mj1` | `mj2` | `mj1s` (con ruido) | `mj1s2` (doble de ruido) |
|---|---|---|---|---|---|
| `lat9s_pi` semilla 0 | 90,9 (4,5) % | 90,9 (4,2) % | 86,6 (8,3) % | 91,1 (4,8) % | 91,8 (5,0) % |
| `lat9s_pi` semilla 1 | 91,1 (9,8) % | 91,4 (9,5) % | 89,0 (13,7) % | 92,0 (9,5) % | 92,4 (9,0) % |
| **`lat9s_pi` semilla 2 (mediana)** | 91,8 (5,5) % | 92,7 (4,7) % | 85,1 (9,8) % | **92,9 (6,3) %** | 93,9 (5,7) % |
| `lat7m_pi` semilla 0 (memoria sin ruido, exp. 29) | 90,5 (8,8) % | 91,1 (8,0) % | 87,2 (10,2) % | 83,1 (17,0) % | 60,0 (26,5) % |
| `lat5f_pi` semilla 1 (filtro) | 88,1 (9,0) % | 88,3 (9,3) % | 84,5 (12,3) % | 92,6 (8,7) % | 92,0 (9,3) % |
| `ss10` (los 3, sin regla) | 94,6 (5,2) % | 94,8 (5,5) % | 90,9 (9,2) % | 94,4 (5,3) % | 94,2 (6,2) % |
| `mm10` (exp. 29, sin regla) | 93,1 (7,5) % | 94,4 (6,3) % | 90,7 (8,8) % | 82,1 (18,7) % | 64,6 (30,8) % |
| `cp10` (filtro, sin regla) | 94,6 (5,2) % | 95,9 (5,8) % | 90,3 (12,0) % | 95,2 (5,5) % | 91,6 (10,2) % |
| **`ss10_cal`** (los 3, con regla) | 93,5 (4,2) % | 93,1 (4,5) % | 89,0 (7,7) % | **92,9 (4,5) %** | 92,6 (5,5) % |
| `cp10_v4a` (filtro, con regla; exp. 27) | 93,5 (3,7) % | 94,2 (3,2) % | 89,4 (9,0) % | 93,3 (3,0) % | 89,2 (6,5) % |
| `octava` | 89,9 (4,2) % | 88,8 (5,2) % | 73,6 (12,0) % | 92,7 (2,0) % | sin medir |

Entrenamientos: 295 000 / 280 000 / 314 000 actualizaciones y 5,9 / 6,1 / 6,0 millones de pasos contados (faltan en la cuenta los de los 14 minutos repetidos por el corte).

- **Semilla mediana: la 2** (1 442 / 1 463 / 1 454 maniobras completadas sumando `mj1`, `mj2` y `mj1s`).
- **P1 · ¿Aguanta el ruido la memoria?**
  - **Frente a la memoria del experimento 29, con ruido: supera.** 92,9 % frente a 83,1 % (+9,9 puntos; 67 escenarios a favor y 14 en contra, p < 0,0001) y choca mucho menos (6,3 % frente a 17,0 %; 21 / 85, p < 0,0001).
  - **Consigo mismo, con ruido frente a sin ruido: por la letra de la regla, no aguanta.** Completa lo mismo (92,9 % frente a 92,7 %; 8 / 7, p = 1), pero choca más con ruido (6,3 % frente a 4,7 %; 11 / 1, p = 0,006). Son 1,6 puntos de choques, lejos de los 9 que perdía la memoria del 29, pero la regla fijada cuenta cualquier aumento con p < 0,05.
  - Con el doble de ruido, el borde de lo entrenado, sigue igual (93,9 % y 5,7 % de choques).
- **P2 · ¿Cuesta algo sin ruido? No.** Frente a `lat7m_pi` semilla 0 en `mj1` y `mj2`: 88,9 % frente a 89,1 % (58 / 60, p = 0,93) y no choca más (7,2 % frente a 9,1 %; 55 / 77, p = 0,07).
- **Los tres juntos sin regla (descripción):** `ss10` sustituye a `cp10` en los dos bloques. Sin ruido, 92,8 % frente a 93,1 % (30 / 33, p = 0,80) y menos choques (7,3 % frente a 8,9 %; 31 / 50, p = 0,04). Con ruido, 94,4 % frente a 95,2 % (11 / 15, p = 0,56) y los mismos choques (5,3 % y 5,5 %).
- **La nota con que el modelo se ve a sí mismo ya no se hunde con ruido.** En las maniobras que `ss10` completa, la nota mínima tiene de mediana 12,2 (`mj1`), 11,7 (`mj2`) y 12,1 (`mj1s`). En `mm10` era 26,9 sin ruido y −0,4 con ruido.
- **Umbrales de la regla de parar** (cuenta fija, con `mj1`, `mj2` y `mj1s` juntas): no arranca por debajo de −6,54 y abandona por debajo de −26,62. Con la cuenta antigua (solo `mj1` y `mj2`) habrían sido −7,97 y −27,36.
- **P3 · ¿Sirve como modelo completo? (decide) Sí: `ss10_cal` sustituye a `cp10_v4a` en los dos bloques.**
  - **Sin ruido:** 91,1 % frente a 91,8 % (−0,7 puntos; 38 / 46, p = 0,45) y los mismos choques (6,1 % los dos; 45 / 45).
  - **Con ruido:** 92,9 % frente a 93,3 % (−0,4 puntos; 17 / 19, p = 0,87); choca en el 4,5 % frente al 3,0 % (21 / 12, p = 0,16).
- **Frente a `octava`** (se informa): sin ruido completa 9,9 puntos más (129 / 23, p < 0,0001) y choca menos (6,1 % frente a 8,6 %; p = 0,02). Con ruido completa lo mismo (92,9 % frente a 92,7 %; 17 / 16) y **choca más** (4,5 % frente a 2,0 %; 23 / 8, p = 0,01).
- **Con el doble de ruido** (descripción): `ss10_cal` completa más que `cp10_v4a` (92,6 % frente a 89,2 %; 35 / 17, p = 0,02) con choques parecidos (5,5 % y 6,5 %).
- **Tiempo por decisión:** 22 ms de mediana.

### El punto débil: se para menos en las maniobras imposibles

| | No arranca (posibles / imposibles) | Abandona (posibles / imposibles) | Choca (posibles / imposibles) |
|---|---|---|---|
| `ss10_cal`, sin ruido | 0,7 / 12,7 % | 2,1 / 4,0 % | 3,1 / **31,7 %** |
| `cp10_v4a`, sin ruido | 0,7 / 22,2 % | 2,7 / 13,5 % | 4,2 / 22,2 % |
| `ss10_cal`, con ruido | 0,7 / 14,3 % | 1,3 / 0,0 % | 1,9 / **27,0 %** |
| `cp10_v4a`, con ruido | 0,9 / 22,2 % | 2,8 / 19,0 % | 2,4 / 7,9 % |

- **En las maniobras posibles choca igual o menos que `cp10_v4a`; en las imposibles, más:** sin ruido 31,7 % frente a 22,2 % (25 / 13, p = 0,07) y con ruido 27,0 % frente a 7,9 % (14 / 2, p = 0,004).
- **La regla fijada no lo recoge,** porque cuenta los choques de todos los episodios juntos y las imposibles son 63 de 600. Hay que leer el veredicto con esto delante.
- **Explicación probable:** los umbrales salen muy bajos (abandona por debajo de −26,6; el del experimento 29 era −4,6), así que la regla casi no abandona. La cuenta fija mira el 1,4 % peor de las maniobras completadas, y estos modelos completan algunas con notas muy bajas.
- **Por tipo de escenario** (`ss10_cal` sin ruido / con ruido; entre corchetes `cp10_v4a`):
  - dentro de distribución: 90,4 (3,8) / 93,3 (1,7) % [91,2 (3,8) / 92,5 (2,5) %];
  - geometría nueva: 97,5 (1,7) / 98,3 (0,8) % [99,2 (1,7) / 99,2 (0,8) %];
  - vehículo nuevo: 84,8 (7,9) / 84,8 (6,7) % [85,3 (7,1) / 86,6 (4,2) %];
  - los dos: 91,5 (0,8) / 94,1 (0,8) % [92,8 (6,2) / 94,1 (5,0) %];
  - al límite de lo posible: 86,5 (19,5) / 91,7 (15,0) % [84,4 (14,0) / 91,7 (3,0) %].
- **Candidato: `ss10_cal`.** Se confirma una sola vez en `eval_set_v10` (semilla 2037), como estaba fijado: examen `12453343` y cinco trabajos `12453344_[0-4]` (`ss10_cal` y `cp10_v4a` en `mj1`, `mj2` y `mj1s`; `octava` en las tres por separado). Tareas en `cluster/tareas/lat31_v10.txt` y `lat31_conf.txt`.

## Confirmación en `eval_set_v10` (9 dic 2026)

**En una línea:** confirmado. Los tres modelos con memoria entrenada con ruido y regla de parar (`ss10_cal`) sustituyen al modelo con filtro del experimento 27 sin ruido y con ruido; en este examen, además, completan más. El punto débil también se repite: en las maniobras imposibles chocan más.

El examen (`12453343`) y los cinco trabajos (`12453344_[0-4]`) acabaron bien. `eval_set_v10` (semilla 2037; 1 200 escenarios, 1 058 posibles). Maniobras completadas y, entre paréntesis, choques:

| Modelo | Sin ruido (`mj1` y `mj2`) | Con ruido (`mj1s`) | `mj1` | `mj2` |
|---|---|---|---|---|
| **`ss10_cal`** (memoria con ruido) | **92,1 % (5,8 %)** | **95,0 % (3,2 %)** | 95,6 (3,7) % | 88,7 (8,0) % |
| `cp10_v4a` (filtro, experimento 27) | 89,5 % (7,2 %) | 92,6 % (4,1 %) | 92,5 (4,4) % | 86,4 (10,0) % |
| `octava` | 83,1 % (8,3 %) | 92,0 % (2,8 %) | 90,5 (4,4) % | 75,6 (12,2) % |

- **Frente a `cp10_v4a` (decide): sustituye en los dos bloques.**
  - **Sin ruido:** +2,6 puntos (116 escenarios a favor y 60 en contra, p < 0,0001) y menos choques (5,8 % frente a 7,2 %; 76 / 109, p = 0,02).
  - **Con ruido:** +2,4 puntos (47 / 22, p = 0,004) y no choca más (3,2 % frente a 4,1 %; 30 / 40, p = 0,28).
  - Con el criterio de siempre, en los dos bloques **supera**. En desarrollo empataba (−0,7 y −0,4 puntos), así que la ventaja hay que tomarla con cuidado: lo que estaba fijado, y se cumple, es que sustituye.
- **Frente a `octava` (se informa):**
  - sin ruido completa 9,0 puntos más (235 / 44, p < 0,0001) y choca menos (5,8 % frente a 8,3 %; 103 / 163, p = 0,0003);
  - con ruido completa 3,0 puntos más (51 / 19, p = 0,0002) y choca lo mismo (3,2 % frente a 2,8 %; 36 / 31, p = 0,63). En desarrollo chocaba más que `octava` con ruido; aquí no.
- **El punto débil se confirma: las maniobras imposibles.**

  | | No arranca (posibles / imposibles) | Abandona (posibles / imposibles) | Choca (posibles / imposibles) |
  |---|---|---|---|
  | `ss10_cal`, sin ruido | 0,9 / 7,7 % | 1,1 / 4,9 % | 2,9 / **27,5 %** |
  | `cp10_v4a`, sin ruido | 1,5 / 22,5 % | 2,0 / 14,8 % | 5,7 / 18,3 % |
  | `octava`, sin ruido | | | 8,0 / 10,6 % |
  | `ss10_cal`, con ruido | 1,0 / 9,2 % | 0,4 / 3,5 % | 1,1 / **19,0 %** |
  | `cp10_v4a`, con ruido | 1,6 / 23,2 % | 2,3 / 24,6 % | 3,6 / 7,7 % |
  | `octava`, con ruido | | | 2,5 / 5,6 % |

  - En las maniobras posibles choca menos que los otros dos (frente a `cp10_v4a`: 27 / 86 sin ruido y 6 / 32 con ruido, p < 0,0001).
  - En las imposibles choca más que `cp10_v4a` (49 / 23, p = 0,003 sin ruido; 24 / 8, p = 0,007 con ruido) y más que `octava` (71 / 23 y 27 / 8, p < 0,002).
  - La regla de parar casi no actúa: deja sin arrancar el 8–9 % de las imposibles (la de `cp10_v4a`, el 23 %) y abandona el 4–5 % (15–25 %).
- **Por tipo de escenario** (sin ruido / con ruido; `ss10_cal` y, entre corchetes, `cp10_v4a`):
  - dentro de distribución: 92,5 (4,2) / 94,3 (2,1) % [90,6 (4,4) / 94,3 (0,4) %];
  - geometría nueva: 95,8 (0,4) / 97,5 (0,4) % [95,8 (1,5) / 95,8 (1,7) %];
  - vehículo nuevo: 88,6 (5,4) / 91,3 (2,9) % [83,4 (12,1) / 85,2 (10,4) %];
  - los dos: 93,7 (2,1) / 96,2 (1,7) % [90,6 (4,8) / 94,1 (3,8) %];
  - al límite de lo posible: 84,9 (19,8) / 94,0 (11,0) % [80,7 (14,8) / 91,6 (5,0) %].
- **Tiempo por decisión:** 22 ms de mediana.
- **`eval_set_v10` queda usado.** No se ha tocado nada después de verlo. El siguiente examen sin usar sería `eval_set_v11` (semilla 2038).

**Conclusión.** El modelo del mundo con memoria ya no necesita el filtro de partículas ni las ecuaciones de la bicicleta, tampoco con ruido de sensores: bastó entrenarlo con ruido, sin añadir ningún filtrado escrito a mano y sin decirle cuánto ruido hay. Es el mejor modelo medido hasta ahora en MuJoCo en maniobras completadas. **Pero el modelo adoptado no cambia**, por tres razones:

- **Las maniobras imposibles.** Cuando la maniobra no se puede hacer, este modelo lo intenta y choca en el 19–28 % de los casos; `octava`, en el 6–11 %. La regla de parar, calculada con la cuenta fija, apenas lo frena. Hay que resolverlo antes de plantear adoptarlo (otra forma de fijar los umbrales, o lo que enseñó el experimento 28 sobre reconocer imposibles), en otro experimento y con otro examen.
- **El ruido es blanco.** El error de un GNSS real dura segundos; eso no está medido aquí.
- **Solo MuJoCo,** como desde el experimento 21.

Cautela que sigue en pie: estos tres entrenamientos tuvieron un corte en medio (cuota de ficheros) y se reanudaron.
