# Experimento 34 · Una física que el modelo no ha visto, y reajustarlo con registros de conducción

**Pregunta:** todo lo confirmado del modelo del mundo está medido en terrenos de la misma familia que los de su entrenamiento. Dos preguntas, en este orden:

1. **¿Cuánto pierde en una física que no ha visto?**
2. **Donde pierda, ¿cuánto recupera con unos minutos de conducción grabada, sin conducir más y sin que nadie le diga cómo es el vehículo ni el terreno?**

**De dónde sale.** Vía 4 del análisis del 7 de diciembre de 2026: usar una física no vista como si fuera "el vehículo real" y reajustar el modelo con registros. Pedida el 9 de diciembre con "Sí, prepárala". Es la única de aquellas cinco vías sin empezar.

## Qué se sabe antes de empezar

- **El modelo:** `ss10_r`, los tres modelos del mundo con memoria del experimento 31, con la regla de parar del experimento 33. En `eval_set_v11` completa el 91,7 % sin ruido y el 94,6 % con ruido.
- **Lo que vio al entrenar:** MuJoCo con el terreno sorteado en cada episodio: agarre entre 0,3 y 1,0, pendiente hasta 10°, ruido de sensores entre nada y el doble del nominal.
- **Lo que no se ha medido nunca:**
  - un terreno fuera de esos rangos;
  - fallos de los actuadores sobre MuJoCo. La "dinámica reservada" del experimento 11 (ruedas descentradas, dirección lenta...) existe desde noviembre para esto, pero solo estaba escrita para el simulador propio;
  - el modelo del mundo en el simulador propio, que es donde está medida la octava ronda.
- **Por qué se puede reajustar sin etiquetas.** La parte del modelo que predice "qué pasará después de esta orden" aprende comparando con lo que pasó de verdad. Para eso basta un registro de lo que midieron los sensores y de las órdenes que se dieron.

No hay ningún dato previo de cuánto pierde: por eso el experimento va por pasos, con una regla fijada para pasar de uno a otro.

## Qué se construye (fijado el 9 dic 2026, antes de lanzar)

**Tres físicas que ningún modelo ha visto**, las tres en MuJoCo (`envs/fisica_mujoco.py`, `examen.sh`):

| Condición | Qué es | Por qué no la ha visto |
|---|---|---|
| `mjr` (actuadores) | terreno de campo (nivel 1) con la dinámica reservada de nivel 1: ruedas descentradas hasta 2°, dirección que no gira a más de 25°/s, tope de giro recortado a un lado hasta un 20 %, avance hasta un 15 % mayor del que marcan las ruedas | ningún entrenamiento ni filtro la ha usado nunca |
| `mjb` (barro) | agarre entre 0,18 y 0,28, casi llano (0–2°) | el entrenamiento no baja de 0,3 |
| `mjl` (ladera) | pendiente de 11 a 15°, con buen agarre (0,75–1,0) | el entrenamiento no pasa de 10° |

- **Con ruido de sensores:** las mismas con una `s` (`mjrs`, `mjbs`, `mjls`), ruido nominal.
- **Las dos de terreno se pueden conducir:** la tracción es trasera, y el vehículo sube mientras la mitad del agarre supere a la pendiente. En barro y en ladera lo supera con margen (hay una prueba que lo comprueba). En el terreno más duro del entrenamiento no siempre.
- **De la dinámica reservada se aplican 4 de sus 6 efectos.** La deriva cuesta abajo y las sacudidas del rumbo no: en MuJoCo eso lo pone el terreno.

**Paso A · Cuánto pierde** (sin entrenar nada). `ss10_r`, `cp10_v4a` y `octava` en las seis condiciones, con `dev_set_v2`. Además, `ss10_r` y `cp10_v4a` en el simulador propio (`base` y `ambas`), donde `octava` juega en casa.

**Paso B · Reajustar con registros**, en una sola de las tres físicas (la regla de abajo dice cuál):

1. **Grabar registros** (`registrar.py`). `ss10_r` conduce 180 minutos en la física nueva, con ruido de sensores nominal, en escenarios de la biblioteca de entrenamiento (no los del examen). Conduce como lo haría desplegado: sin explorar y con su regla de parar. Cuando la regla para, el registro del episodio se corta ahí.
   - **Qué se guarda:** lo que miden los sensores, las órdenes y el premio. El premio se calcula con el mapa y el camino guía, como en simulación.
   - **Qué no se guarda:** nada del vehículo ni del terreno.
2. **Reajustar** (`reajustar.py`) cada uno de los tres modelos con los primeros 10, 30 o 180 minutos de registros, sin conducir más. Dos variantes:

   | Variante | Qué aprende | Qué no toca |
   |---|---|---|
   | `m` (solo el modelo del mundo) | predecir qué pasará, el premio y el final del episodio | el codificador, la memoria, el valor y la política: propone las mismas órdenes, pero las puntúa y decide parar con una imaginación corregida |
   | `t` (todo) | la actualización completa del entrenamiento, también el valor y la política | nada |

   - **Mezcla:** cada actualización lleva mitad de registros y mitad de datos de simulación en las condiciones de entrenamiento (6 horas, grabadas igual), para que no olvide lo que sabía.
   - **Cuánto aprende:** hasta 3 000 actualizaciones, a un tercio del paso de aprendizaje del entrenamiento.
   - **Cuándo para, sin etiquetas:** la última quinta parte de los registros se aparta y no se aprende de ella. Cada 250 actualizaciones se mide ahí el error del modelo del mundo, y se queda con la actualización de menor error. Si ninguna mejora al modelo sin tocar, se queda sin tocar.
3. **El techo:** los tres modelos siguen entrenando hora y media dentro de la física nueva, conduciendo todo lo que quieran (`entrenar.py`, reanudando el experimento 31). No es un reajuste con registros: dice hasta dónde se puede llegar si esa física entra en el entrenamiento.
4. **Examinar** los seis conjuntos reajustados y el techo, todos con la regla de parar del experimento 33 sin cambiar.

| Nombre | Qué es |
|---|---|
| `ss10_r` | el modelo sin reajustar |
| `ra_m10`, `ra_m30`, `ra_m180` | reajustado solo el modelo del mundo, con 10, 30 y 180 minutos |
| `ra_t10`, `ra_t30`, `ra_t180` | reajustado todo, con 10, 30 y 180 minutos |
| `ra_techo` | seguido entrenando dentro de la física nueva |
| `cp10_v4a`, `octava` | las referencias de siempre. Las dos se adaptan solas mientras conducen (filtro de partículas), sin reajuste aparte |

## Reglas (fijadas el 9 dic 2026, antes de lanzar)

- **Cómo se mide:** `dev_set_v2` (600 escenarios, 537 posibles), escenario a escenario (McNemar exacto). En cada física, dos bloques: sin ruido y con ruido.
- **Criterios de siempre:**
  - **supera:** completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05;
  - **no llega:** completa menos con p < 0,05;
  - **sustituye:** no "no llega", no queda más de 2 puntos por debajo y no choca más con p < 0,05.

**Paso A.**

- **"Cae" en una física** si, en alguno de los dos bloques, `ss10_r` completa al menos 3 puntos menos que él mismo en campo (`mj1` o `mj1s`) con p < 0,05, o choca en al menos 3 puntos más de escenarios con p < 0,05.
- **Se informa:** en cada física, `ss10_r` frente a `cp10_v4a` y frente a `octava`; y en el simulador propio, `ss10_r` frente a `octava`. Esto último es la medida que faltaba para comparar los dos en casa de la octava.
- **Física del paso B:** de las que caen, la que más maniobras completadas pierde sin ruido.
- **Si no cae en ninguna,** no hay paso B: la conclusión es que aguanta estas tres físicas, y se dice frente a quién.

**Paso B** (en la física elegida, F; bloques: `F` sin ruido y `Fs` con ruido).

- **"Mejora":** frente a `ss10_r`, supera en al menos un bloque, y en el otro ni "no llega" ni choca más con p < 0,05.
- **"No olvida":** sustituye a `ss10_r` en campo, en los dos bloques de siempre (`mj1` + `mj2`, y `mj1s`).
- **P1 (decide) · ¿Basta media hora de registros para el modelo del mundo?** `ra_m30` mejora y no olvida.
- **P2 · ¿Y reajustándolo todo?** Lo mismo con `ra_t30`.
- **P3 · ¿Cuánto del camino hasta el techo?** Si `ra_techo` supera a `ss10_r` en F, qué parte de esa diferencia recupera cada reajuste. Si no la supera, el límite en F es la física y no hay nada que recuperar.
- **P4 · ¿Cuántos minutos hacen falta?** La curva 10 / 30 / 180, descriptiva.
- **Candidato:** entre los seis reajustes que mejoran y no olvidan, el que más maniobras completa en F sumando los dos bloques. Si dos quedan a menos de medio punto, el de menos minutos; si empatan, `m`.
- **Confirmación:** una sola vez, en `eval_set_v12` (semilla 2039, 1 200 escenarios), en F, Fs, `mj1`, `mj2` y `mj1s`. **Decide lo mismo:** el candidato mejora y no olvida frente a `ss10_r`. Se informa frente a `ra_techo`, `cp10_v4a` y `octava`.
- **Se informa además:** qué actualización eligió cada reajuste y cómo baja el error en los registros apartados; cuántas veces para la regla y cuántos choques en imposibles; el desglose por tipo de escenario; si `ra_techo` olvida el campo.
- **Si no hay candidato,** la conclusión es que con registros así no basta, y se dice qué ha faltado según el techo. `eval_set_v12` no se toca. **No hay más tandas.**
- **Adoptar:** no se adopta ningún modelo con este experimento. `octava` sigue siendo el adoptado.

**Pronóstico, escrito antes:**

- **Paso A:** caerá en barro y en ladera, y menos o nada con los actuadores (la memoria ya identifica vehículos distintos). En el simulador propio quedará por debajo de `octava`.
- **Paso B:** `m` mejorará poco, porque la política propone las mismas órdenes. `t` es una incógnita: aprender valor y política con tan pocos datos puede estropearlo. El techo quedará claramente por encima de los dos. Lo más probable es que P1 salga que no.

## Cautelas (escritas antes de lanzar)

- **Las tres físicas las he definido yo,** con magnitudes razonables pero sin medidas de un vehículo. No son "el vehículo real": son tres formas de salirse de lo entrenado.
- **El paso B se hace en la peor de las tres.** Eso favorece encontrar algo que recuperar; se dice así.
- **Los registros los conduce el propio modelo,** sin explorar y parando cuando su regla lo dice. Son datos estrechos: casi no contienen choques ni maniobras raras. Es lo realista, y puede no bastar.
- **El premio de los registros se calcula con el mapa y el camino guía.** No es una etiqueta humana, pero tampoco es solo lo que miden los sensores.
- **`t` aprende valor y política de muy pocos datos** (10 minutos son unos 25 episodios). Puede salir peor que no tocar nada.
- **Parar por el error en los registros apartados** no garantiza que conduzca mejor: predecir mejor y conducir mejor no son lo mismo.
- **La regla de parar no se recalibra.** Sus umbrales son los del experimento 33.
- **El techo entrena solo en la física nueva** y puede olvidar el campo. Sirve como techo en F, no como modelo.
- **Las etiquetas de "posible" son geométricas.** En barro o en ladera alguna maniobra posible sobre el papel puede no serlo.
- **El ruido es blanco** y **todo sigue siendo simulación.** El simulador propio solo se mide en el paso A.
- **`dev_set_v2` ya se ha usado muchas veces** con estos modelos.
- **Coste:** el paso A son exámenes (minutos; `octava`, unos 20 minutos por condición). El paso B, 18 reajustes de unos minutos y 3 entrenamientos de hora y media con 32 núcleos.

## Paso A · Resultado (9 dic 2026)

**Maniobras posibles completadas en `dev_set_v2`** (537 posibles; entre paréntesis, % de los 600 escenarios en que choca):

| Condición | `ss10_r` | `cp10_v4a` | `octava` |
|---|---|---|---|
| Campo (`mj1`), lo entrenado | 93,3 (3,0) | 94,2 (3,2) | 88,8 (5,2) |
| Campo con ruido (`mj1s`) | 93,1 (2,7) | 93,3 (3,0) | 92,7 (2,0) |
| Actuadores (`mjr`) | 91,6 (4,0) | 92,0 (6,7) | 85,7 (8,2) |
| Actuadores con ruido (`mjrs`) | 92,2 (3,8) | 91,1 (5,3) | 89,0 (4,2) |
| Barro (`mjb`) | 94,8 (3,0) | 94,4 (4,2) | 80,8 (9,0) |
| Barro con ruido (`mjbs`) | 95,0 (2,2) | 93,1 (5,3) | 86,4 (7,2) |
| **Ladera (`mjl`)** | **82,3 (6,7)** | 87,2 (9,8) | 73,4 (15,8) |
| **Ladera con ruido (`mjls`)** | **82,1 (7,8)** | 87,5 (9,8) | 79,0 (12,7) |
| Simulador propio (`base`) | 92,4 (2,7) | 92,4 (3,7) | 93,1 (0,3) |
| Simulador propio con todo (`ambas`) | 89,6 (3,2) | 88,3 (6,0) | 91,4 (1,8) |

**La regla, aplicada a `ss10_r` frente a sí mismo en campo:**

| Física | Sin ruido | Con ruido | Veredicto |
|---|---|---|---|
| Actuadores | −1,7 puntos (p = 0,06); choques +1,0 (p = 0,26) | −0,9 (p = 0,33); choques +1,1 (p = 0,14) | aguanta |
| Barro | +1,5 (p = 0,08); choques iguales | +1,9 (p = 0,013); choques −0,5 | aguanta |
| Ladera | **−11,0 (p < 0,001); choques +3,7 (p < 0,001)** | **−11,0 (p < 0,001); choques +5,1 (p < 0,001)** | **cae** |

- **Solo cae en la ladera, y el paso B se hace ahí** (`mjl`). Es la única que cae; no ha habido que elegir.
- **El barro no le afecta.** Completa incluso algo más que en campo, porque el barro es casi llano y el campo tiene hasta 6° de pendiente. Lo que le cuesta es la pendiente, no el agarre.
- **Cómo falla en la ladera:** en las maniobras posibles abandona el 11,9 % (en campo, el 1,3 %) y se le acaba el tiempo en el 11,7 % (en campo, el 4,5 %). Chocar, choca en el doble de escenarios.

**Frente a las referencias, en cada física:**

- **Frente a `octava`:** la supera en las tres físicas sin ruido (+6,0 con actuadores, +14,0 en barro, +8,9 en ladera) y con ruido en actuadores (+3,2) y barro (+8,6). En ladera con ruido empata (+3,2, p = 0,08) y choca menos (p = 0,002). `octava` pierde más que él en las tres: −3 con actuadores, −8 en barro, −15 en ladera.
- **Frente a `cp10_v4a`:** empata en actuadores y en barro, chocando menos en dos de los cuatro bloques. **En ladera no llega:** −4,8 (p = 0,005) y −5,4 (p = 0,001). El modelo con filtro, que no tiene memoria, aguanta mejor la pendiente no vista (pierde 7 puntos y no 11), aunque choca más (9,8 % frente a 6,7 %, p = 0,03 sin ruido).

**En el simulador propio, que es la medida que faltaba:**

- `base`: 92,4 % frente al 93,1 % de `octava` (p = 0,57), pero choca más: 2,7 % frente a 0,3 % (14 escenarios frente a 0, p < 0,001). **Empata en maniobras y no la sustituye, por los choques.**
- `ambas`: 89,6 % frente a 91,4 % (p = 0,17); choques 3,2 % frente a 1,8 % (p = 0,13). La sustituye según el criterio.
- Es la primera vez que un modelo del mundo, entrenado solo en MuJoCo, se acerca a `octava` en su propio simulador. No basta para adoptarlo: choca más allí.

**El pronóstico, comparado:** acerté en la ladera y en los actuadores. Fallé en el barro (dije que caería) y en el simulador propio (dije que quedaría por debajo de `octava`; empata en maniobras).

## Paso B · Resultado en ladera (9 dic 2026)

**Lo que se grabó y se entrenó:**

- **Registros en ladera:** 495 episodios, 186 minutos. `ss10_r` completa el 84,8 %, choca en el 2,2 % y su regla para en el 11,5 %.
- **Simulación para no olvidar:** 966 episodios, 366 minutos en las condiciones de entrenamiento (completa el 94,7 %, choca en el 0,8 %).
- **Reajustes:** 18 (3 modelos × 2 variantes × 3 presupuestos), entre 1,5 y 4 minutos cada uno.
- **Techo:** hora y media más de entrenamiento por modelo, dentro de la ladera (unos 1,6 millones de pasos cada uno).

**Maniobras posibles completadas en `dev_set_v2`** (entre paréntesis, % de escenarios en que choca; todos con la regla de parar del experimento 33):

| Modelo | Ladera | Ladera con ruido | Campo | Campo con ruido | Choca en imposibles (ladera) |
|---|---|---|---|---|---|
| `ss10_r` (sin reajustar) | 82,3 (6,7) | 82,1 (7,8) | 91,1 (4,2) | 93,1 (2,7) | 12,7 |
| `ra_m10` | 86,2 (10,0) | 85,7 (8,2) | 92,3 (6,1) | 95,3 (4,3) | 39,7 |
| `ra_m30` | 82,1 (7,0) | 82,5 (7,3) | 91,2 (5,2) | 94,6 (2,7) | 20,6 |
| `ra_m180` | 84,9 (8,2) | 83,8 (9,0) | 92,3 (5,8) | 94,4 (4,7) | 34,9 |
| `ra_t10` | 83,8 (11,5) | 86,4 (10,2) | 89,0 (7,5) | 92,6 (6,3) | 36,5 |
| `ra_t30` | 79,1 (7,2) | 79,0 (8,3) | 89,7 (5,0) | 90,9 (4,8) | 12,7 |
| `ra_t180` | 88,1 (8,7) | 90,3 (6,8) | 91,4 (6,4) | 92,9 (5,3) | 31,7 |
| `ra_techo` | 80,1 (1,5) | 79,5 (2,2) | 83,3 (1,7) | 84,9 (1,7) | 6,3 |
| `cp10_v4a` | 87,2 (9,8) | 87,5 (9,8) | 91,8 (6,1) | 93,3 (3,0) | 25,4 |
| `octava` | 73,4 (15,8) | 79,0 (12,7) | 81,2 (8,6) | 92,7 (2,0) | 12,7 |

**Las preguntas, con las reglas fijadas:**

- **P1 (decide) · ¿Basta media hora de registros para el modelo del mundo? No.** `ra_m30` queda igual que `ss10_r` en ladera (−0,2 y +0,4 puntos; p = 1 y p = 0,80). Dos de sus tres modelos se quedaron sin tocar: ninguna actualización bajaba el error en los registros apartados.
- **P2 · ¿Y reajustándolo todo? No.** `ra_t30` no llega con ruido (−3,2, p = 0,043) y pierde 3,2 sin ruido (p = 0,07).
- **P3 · Camino hasta el techo: no se puede calcular.** `ra_techo` no supera a `ss10_r` en ladera: completa algo menos (−2,2 y −2,6; p = 0,24 y 0,19) y choca mucho menos (1,5 % frente a 6,7 %, p < 0,001). Además olvida el campo (−7,7 y −8,2 puntos, p < 0,001), como avisaban las cautelas. La regla escrita decía que en ese caso "el límite es la física". **El diagnóstico de abajo muestra que esa lectura es falsa:** el límite lo pone la regla de parar.
- **P4 · Minutos: la curva no es ordenada.** Con `m`: +3,9 / −0,2 / +2,6 puntos con 10 / 30 / 180 minutos. Con `t`: +1,5 / −3,2 / +5,8. Depende más de qué actualización elige cada modelo que de los minutos.
- **`m` frente a `t`:** con 180 minutos `t` completa más (88,1 frente a 84,9, p = 0,04; con ruido 90,3 frente a 83,8, p < 0,001). Con 30 minutos es al revés.
- **Candidato: ninguno.** Ningún reajuste mejora y además no olvida:
  - `ra_t180` es el único que mejora en ladera (+5,8 y +8,2 puntos, p < 0,001 en los dos bloques). Pero en campo choca más que `ss10_r` (6,4 % frente a 4,2 %, p = 0,001; con ruido 5,3 % frente a 2,7 %, p = 0,005).
  - `ra_m10` y `ra_t10` superan con ruido, pero sin ruido chocan más (p = 0,008 y p < 0,001).
  - `ra_m30` y `ra_m180` empatan en ladera y chocan más en campo.
- **`eval_set_v12` no se ha usado.** Está construido (semilla 2039) y sigue siendo el siguiente examen sin usar.

**Qué eligió cada reajuste:**

- **5 de los 18 se quedaron sin tocar** (actualización 0): un modelo de `m10`, dos de `m30`, uno de `t10` y uno de `t30`.
- **El error en los registros apartados baja poco:** como mucho un 9 %, y lo normal es entre un 1 y un 5 %. En la mayoría vuelve a subir tras las primeras 250–500 actualizaciones.
- **El modelo sin tocar ya predecía la ladera casi igual que el campo:** error de 0,087 a 0,108 en los registros de ladera frente a 0,077–0,088 en los datos de simulación. Había poco "mundo" que corregir.

## Diagnóstico, hecho después (9 dic 2026): el problema en ladera es la regla de parar

**Esto no estaba en las reglas y no decide nada.** Lo hice al ver que el techo no salía por encima. Son 4 exámenes en `dev_set_v2` con los mismos modelos **sin la regla de parar** (`sr_*`, `cluster/tareas/lat34_sinregla.txt`, trabajo `12476213`).

| Modelo, sin regla de parar | Ladera | Ladera con ruido | Choca en imposibles (ladera) |
|---|---|---|---|
| Sin reajustar, en campo (`ss10`, experimento 31) | 94,8 (5,5) | 94,4 (5,3) | — |
| Sin reajustar (`sr_ss10`) | 90,9 (9,5) | 89,8 (9,8) | 39,7 |
| Reajustado `m180` (`sr_m180`) | 90,9 (10,5) | 90,1 (11,0) | 47,6 |
| Reajustado `t180` (`sr_t180`) | 90,3 (12,2) | 92,6 (11,0) | 54,0 |
| Techo (`sr_techo`) | **94,4 (4,8)** | **93,5 (6,2)** | 25,4 |

- **La conducción cae 4 puntos en ladera, no 11.** Sin regla, `ss10` pasa del 94,8 % en campo al 90,9 % en ladera (p < 0,001), y choca más (5,5 → 9,5 %).
- **Los otros 8,6 puntos los quita la regla de parar.** En ladera abandona 64 maniobras posibles; sin la regla, 44 de ellas se completan y 14 chocan. En campo la regla cuesta 1,5 puntos; en ladera, 8,6.
- **Lo que salta es el voto de choque, no la nota** (corregido el 9 dic; antes decía que eran los umbrales de nota). En 61 de los 64 abandonos, dos de los tres modelos imaginan un choque dos decisiones seguidas. En ladera imaginan un choque en el 0,9 % de las decisiones, el doble que en campo (0,3–0,5 %). La nota apenas baja: mediana 25,5 frente a 29,9.
- **El techo sí es un techo en la conducción.** Sin regla completa el 94,4 % y choca en el 4,8 %: mejor que `sr_ss10` (p = 0,003 y p < 0,001) y que `cp10_v4a` con su regla (87,2 %, p < 0,001). Con la regla del experimento 33 cae al 80,1 %: pierde 77 maniobras posibles y no gana ninguna.
- **Reajustar con registros no mejora la conducción.** `sr_m180` completa lo mismo que `sr_ss10` (90,9 frente a 90,9). `sr_t180` lo mismo sin ruido (90,3) y algo más con ruido (92,6 frente a 89,8, p = 0,03), chocando más.
- **Lo que cambia el reajuste es cuánto para la regla.** `ra_t180` abandona el 5,0 % de las posibles y el 33 % de las imposibles; `ss10_r`, el 11,9 % y el 49 %. Por eso completa más y choca más en las imposibles (31,7 % frente a 12,7 %, p = 0,004). **La mejora de `ra_t180` en ladera no es mejor conducción: es una regla de parar que salta menos.**

## Conclusión (9 dic 2026)

1. **El modelo del mundo aguanta dos de las tres físicas no vistas** (actuadores con fallos y barro) y cae en la tercera (ladera, −11 puntos). En las tres completa más que `octava` (en ladera con ruido la diferencia no es significativa); en ladera queda por debajo del modelo con filtro.
2. **Reajustarlo con registros de conducción no funciona tal como está planteado.** La pregunta que decidía (media hora, solo el modelo del mundo) sale que no. Ningún reajuste mejora en ladera sin chocar más en campo. No hay candidato y no se confirma nada.
3. **Por qué:** el modelo del mundo ya predecía la ladera casi tan bien como el campo, así que los registros apenas le enseñan nada. Lo que falla en ladera es la regla de parar: los modelos imaginan choques de más y la regla abandona maniobras que el modelo sabe hacer. Esto último sale de un diagnóstico hecho después, no de las reglas.
4. **Seguir entrenando dentro de la física nueva sí funciona para conducir** (94,4 % sin regla), pero olvida el campo y deja la regla de parar descalibrada.
5. **En el simulador propio,** el modelo del mundo empata con `octava` en maniobras (92,4 frente a 93,1 %) y choca más (2,7 frente a 0,3 %). `octava` sigue siendo el modelo adoptado.

**Mi pronóstico del paso B, comparado:** acerté en que `m` mejoraría poco y en que P1 saldría que no. Fallé en el techo: dije que quedaría claramente por encima, y con la regla de parar queda por debajo.

**Lo que queda abierto:**

- **La regla de parar no se traslada a una física nueva.** Lo que hay que recalibrar es el voto de choque (experimento 35). Es lo que más maniobras cuesta en ladera.
- **Los registros no llevan choques** (2,2 %) y el reajuste hace que la regla salte menos también en campo. No se ha probado con registros que incluyan fallos.
- **La parada por el error en los registros apartados es ruidosa:** con 10 minutos, lo apartado son 5 episodios.
- **Las tres físicas las definí yo** y todo sigue siendo simulación en MuJoCo, con ruido blanco.

## Estado (9 dic 2026): terminado, sin candidato

- **Prueba de funcionamiento, `12463222`:** pasó (36 min). Pasan las 14 pruebas de las físicas nuevas, del reajuste y de la regla de parar, y las 14 del modelo latente; `ss10_r` en `mj1` acaba igual, episodio a episodio, que en el experimento 33 (600 de 600).
- **Paso A, `12463244_[0-9]`:** hecho (pedido con "Sí, tras la prueba").
- **Paso B en ladera:** registros `12466953`, techo `12466954`, reajustes `12466955`, exámenes `12466956`. Todos completados.
- **`eval_set_v12`** construido (`12466957`) y sin usar.
- **Diagnóstico sin regla:** `12476213`.
- **Código nuevo que queda:** terrenos `barro` y `ladera` y dinámica reservada de los actuadores en MuJoCo (`src/headland_rl/envs/fisica_mujoco.py`, `headland_env.py`, `--terreno-familia` en `scripts/evaluate_regimes.py`); condiciones `mjr`, `mjb`, `mjl` (y con ruido) en `experiments/11_robustez/examen.sh`; `Agente.actualizar` con `mundo=True` y `medir=True` en `experiments/21_latente/tdmpc.py`; `registrar.py`, `reajustar.py` y `tareas.py` en esta carpeta; `tests/test_fisica_nueva.py`.

## Uso

```bash
python experiments/34_latente_fisica_nueva/tareas.py                 # escribe las tareas de la prueba y del paso A
# prueba de funcionamiento
sbatch --job-name=lat34p --time=02:00:00 --export=ALL,TAREAS=cluster/tareas/lat34_prueba.txt cluster/lote.sbatch
# paso A
sbatch --job-name=lat34a --array=0-9 --export=ALL,TAREAS=cluster/tareas/lat34_fisicas.txt cluster/lote.sbatch
# paso B, con la física que salga (por ejemplo mjb)
python experiments/34_latente_fisica_nueva/tareas.py --fisica mjb
```

Los exámenes del paso A quedan, en el CESGA, en las carpetas de cada modelo (`runs/conjunto33/ss10_r`, `runs/conjunto27/cp10_v4a`, `runs/fisica20/octava`); los modelos reajustados, en `runs/latente34/<física>/`, y sus exámenes, en `runs/conjunto34/`.
