# Experimento 33 · Que el modelo del mundo sepa parar en las maniobras imposibles

**Pregunta:** el modelo del experimento 31 (tres modelos del mundo con memoria, entrenados con ruido de sensores) es el que más maniobras completa, pero cuando la maniobra es imposible la intenta y choca más que los demás. Con esos mismos tres modelos, sin entrenar nada, ¿se puede escribir una regla de parar mejor que la de ahora, pagando lo mismo en maniobras completadas?

**De dónde sale.** Es el punto débil que dejó el experimento 31 al confirmarse (9 dic 2026). Pedido ese día con "Sí, prepáralo".

## Qué se sabe antes de empezar

Choques en las maniobras imposibles en `eval_set_v10` (sin ruido / con ruido): `ss10_cal` 27,5 / 19,0 %; `cp10_v4a` (experimento 27) 18,3 / 7,7 %; `octava` 10,6 / 5,6 %.

Mirado el 9 dic con los exámenes de desarrollo que ya había (`dev_set_v2`; no es una prueba, sirve para diseñar):

- **La nota distingue igual de bien que en los modelos anteriores.** La nota es lo que los tres modelos esperan ganar con la orden que eligen. Ordena bien posibles frente a imposibles al empezar (0,86 sobre 1; `mm10` 0,84 y `cp10` 0,90) y maniobras completadas frente a choques (0,90; 0,89 y 0,86). El dato está; lo que falla es cómo se usa.
- **Por qué falla la regla de ahora.** La regla abandona cuando la nota baja de un umbral, y el umbral se pone donde solo se pierde el 1,4 % de las maniobras completadas. En estos modelos, las maniobras largas que acaban bien pasan por notas muy bajas: el 5 % con la nota mínima más baja dura 38 s y 5 tramos de mediana (el resto, 23 s y 3 tramos). Para no perderlas, el umbral baja hasta −26,6 (en el experimento 29 era −4,6) y por debajo casi no queda nada que parar.
- **Subir el umbral sin más no vale.** Contado sobre el examen sin regla: para evitar el 70 % de los choques en imposibles habría que perder el 5 % de las maniobras completadas. Con eso dejaría de sustituir al modelo con filtro.
- **Hace falta una señal mejor, no otro umbral.** Dos candidatas que salen de los mismos modelos:
  - **que la nota baja dure:** una maniobra larga puede pasar por una nota baja un momento; quizá en una imposible se queda abajo;
  - **el choque imaginado:** los modelos ya imaginan 5 segundos para poner la nota. En esa imaginación predicen también si el episodio se acaba y con qué premio: un choque resta 10 y llegar suma 100. Hasta ahora ese dato solo entraba mezclado en la nota. Nunca se ha medido si acierta.
- **Cualquier regla se puede contar sin volver a conducir.** Hasta que la regla para, el vehículo hace exactamente lo mismo que sin regla. Comprobado con `ss10` y `ss10_cal` en `dev_set_v2` (3 000 episodios en cinco condiciones): con la nota grabada del examen sin regla se acierta en todos qué episodios para la regla y cuáles no, y los que no para acaban igual.
  - **Las maniobras que se pierden se cuentan exactas:** 19 previstas y 19 reales sin ruido; 8 y 8 con ruido.
  - **Los choques evitados se cuentan algo de más:** al abandonar, el vehículo tarda en frenar y a veces choca igual. Sin ruido, 4 de los 52 episodios parados (previstos 69 choques, reales 73); con ruido, ninguno.

## Qué se construye (fijado el 9 dic 2026, antes de lanzar)

No se entrena nada. Los modelos son los tres de `runs/latente31/seed_*`, juntos como en `ss10` (imaginan 5 s, nota del más pesimista).

**Lo nuevo en el código** (`experiments/21_latente/regla.py`, `latente.py`, `tdmpc.py`):

| Opción | Qué hace |
|---|---|
| `veto=u`, `aborta=u` | lo de siempre: no arranca si la nota inicial queda por debajo de u; abandona si después baja de u |
| `persiste=k` | abandona solo si la nota lleva k decisiones seguidas por debajo (una decisión cada 0,5 s) |
| `choque=m` | para si al menos m de los 3 modelos imaginan que la orden elegida acaba en choque en los próximos 5 s |
| `choque_k=k` | lo anterior, durante k decisiones seguidas |
| `traza=1` | guarda la nota y los choques imaginados de cada decision, para contar reglas sin volver a conducir |

Sin esas opciones todo se comporta como antes.

**Pasos:**

1. **Grabar.** Se conduce `ss10` sin regla y con `traza=1` (`ss10t`) en `mj1`, `mj2` y `mj1s` sobre dos conjuntos de desarrollo:
   - `dev_set_v2` (600 escenarios, 63 imposibles);
   - `dev_borde_v1` (800 escenarios en la esquina difícil, 425 imposibles; generado el 28 nov para el experimento 17, nunca usado con modelos del mundo).
   En total 4 200 episodios, 1 464 de ellos imposibles.
2. **Elegir la regla** con esas trazas (`elegir.py`), sin más intervención:
   - **Rejilla:** no arrancar por debajo de −15 a 12 (o nunca); abandonar por debajo de −45 a 5 (o nunca), con 1, 2, 4 o 6 decisiones seguidas; choque imaginado por 1, 2 o 3 modelos durante 1, 2 o 4 decisiones (o no usarlo). Unas 60 000 reglas.
   - **Presupuesto:** la regla no puede costar más maniobras completadas que la de ahora en `dev_set_v2`: **19 de 1 074 sin ruido y 8 de 537 con ruido** (lo que pierde `ss10_cal` respecto a `ss10`).
   - **Se elige** la que deja menos choques en los episodios imposibles de todo lo grabado. Si empatan: menos choques en los posibles, menos maniobras perdidas y, después, la regla más simple (solo nota; nota persistente; solo choque imaginado; las dos).
3. **Conducir con la regla elegida** (`ss10_r`) en los dos conjuntos de desarrollo, para ver cuánto se aleja lo real de lo contado.
4. **Si es candidata, confirmar una vez** en un examen nuevo.

| Nombre | Qué es |
|---|---|
| `ss10t` | los 3 modelos sin regla, grabando la traza |
| `ss10_r` | los 3 modelos con la regla elegida |
| `ss10_cal` | los 3 modelos con la regla de ahora (experimento 31): no arranca bajo −6,54, abandona bajo −26,62 |
| `cp10_v4a` | el modelo con filtro del experimento 27 (no arranca bajo 4, abandona bajo −10) |
| `octava` | el modelo adoptado |

## Reglas (fijadas el 9 dic 2026, antes de lanzar)

- **Cómo se mide:** como en el experimento 31. Dos bloques, sin ruido (`mj1` y `mj2` juntas) y con ruido (`mj1s`), escenario a escenario (McNemar exacto).
- **"Sustituye"** (como en los experimentos 29 y 31): no completa menos con p < 0,05, no queda más de 2 puntos por debajo y no choca más con p < 0,05.
- **Candidata** (con `ss10_r` conducido de verdad en desarrollo). Tienen que darse las dos:
  - **a)** `ss10_r` sustituye a `cp10_v4a` en `dev_set_v2`, en los dos bloques;
  - **b)** `ss10_r` choca en menos episodios imposibles que `ss10_cal` con p < 0,05, juntando `dev_set_v2` y `dev_borde_v1` y las tres condiciones.
- **Confirmación:** una sola vez, en `eval_set_v11` (semilla 2038, 1 200 escenarios), con `ss10_r`, `ss10_cal`, `cp10_v4a` y `octava` en `mj1`, `mj2` y `mj1s`. **Deciden las mismas dos condiciones:**
  - **a)** `ss10_r` sustituye a `cp10_v4a` en los dos bloques;
  - **b)** `ss10_r` choca en menos episodios imposibles que `ss10_cal` con p < 0,05, las tres condiciones juntas.
- **Se informa además** (no decide):
  - choques en imposibles frente a `cp10_v4a` y frente a `octava`, por bloque. Es lo que haría falta igualar para plantear adoptar este modelo;
  - `ss10_r` frente a `octava` en maniobras completadas y choques;
  - cuántas veces no arranca o abandona, en posibles e imposibles, y cuántos de los parados chocan igualmente al frenar;
  - la mejor regla de cada familia y qué se ganaría pagando la mitad, el doble o el triple (para discutir el criterio de seguridad con los directores);
  - cuánto acierta el choque imaginado por sí solo;
  - la regla elegida con la mitad de los escenarios, contada en la otra mitad;
  - `mj0`, el doble de ruido (`mj1s2`) y el desglose por tipo de escenario.
- **Si no hay candidata,** la conclusión es que con las señales de estos modelos no se para mejor a este precio, y lo que queda es entrenar viendo maniobras imposibles (la receta del experimento 28, ahora con memoria y ruido). `eval_set_v11` no se toca. **No hay más tandas.**
- **Adoptar:** aunque se confirme, `octava` sigue siendo el modelo adoptado mientras nada de esto esté medido fuera de MuJoCo.
- **Pronóstico, escrito antes:** que la nota baja dure ayudará poco, porque las maniobras largas pasan varios segundos con la nota baja. El choque imaginado es la incógnita. Lo más probable es una mejora parcial: menos choques en imposibles que `ss10_cal`, sin llegar a los de `octava`.

## Cautelas (escritas antes de lanzar)

- **La regla se elige entre 60 000 con los mismos datos con que se cuenta:** saldrá favorecida. Por eso decide el examen nuevo, y se da la cuenta de mitad y mitad.
- **El precio está puesto a mano:** "lo mismo que cuesta la regla de ahora". Cuántas maniobras vale evitar un choque es el criterio de seguridad que sigue pendiente con los directores; por eso se da la curva entera.
- **`dev_borde_v1` son escenarios del mismo tipo que los difíciles del examen** (misma esquina de los rangos, otra semilla). Los umbrales se ajustan con ese tipo de escenario delante; los de `cp10_v4a` también se eligieron mirando `dev_set_v2`.
- **`dev_set_v2` ya se ha usado muchas veces** con estos modelos, y el diseño de este experimento sale de mirarlo.
- **La cuenta sobre trazas da por evitados choques que al frenar ocurren igual** (4 de 52 con la regla de ahora). El paso 3 lo mide.
- **Parar es quedarse quieto donde está.** En una maniobra imposible, quedarse parado a mitad no resuelve el problema del agricultor; solo evita el golpe.
- **El ruido es blanco** y **solo MuJoCo**, como en el experimento 31.
- **Los modelos tuvieron un corte en su entrenamiento** (cuota de ficheros); son los mismos del experimento 31.
- **Coste:** solo exámenes, minutos de cálculo cada uno; `octava` en `dev_borde_v1` y en el examen nuevo, unos 15 minutos por condición.

## Paso 2: la regla elegida (9 dic 2026, escrito antes de conducirla)

Todo lo de este apartado está **contado sobre las trazas**, no conducido. Trazas: 4 200 episodios, 1 464 imposibles; sin regla, 459 de ellos chocan.

**Regla elegida:** `veto=-12:aborta=-42:choque=2:choque_k=2`. Para si 2 de los 3 modelos imaginan un choque durante 2 decisiones seguidas (1 segundo). Los dos umbrales de nota quedan tan bajos que casi no actúan: lo que decide es el choque imaginado.

| Regla (la mejor de cada familia dentro del presupuesto) | Choques en imposibles | Choques en posibles | Completadas perdidas |
|---|---|---|---|
| sin regla | 459 | 88 | 0 |
| la de ahora (`ss10_cal`) | 341 | 72 | 42 |
| solo nota (`veto=-1`) | 232 | 86 | 41 |
| nota persistente (`veto=-1:aborta=-45:persiste=4`) | 230 | 86 | 41 |
| solo choque imaginado (`veto=-12:choque=2:choque_k=2`) | 69 | 74 | 54 |
| **las dos (elegida)** | **69** | **73** | **56** |

- **Lo que sale:** el choque imaginado deja 69 choques en imposibles donde la regla de ahora deja 341. Que la nota baja dure no aporta nada (230 frente a 232), como decía el pronóstico.
- **Gana "las dos" por el desempate** (un choque menos en posibles); en la práctica es la regla de solo choque imaginado.
- **El presupuesto solo ata en `dev_set_v2`,** y ahí cumple: pierde 19 completadas sin ruido y 7 con ruido (la de ahora, 19 y 8). **En `dev_borde_v1` cuesta el doble que la de ahora:** 30 completadas perdidas frente a 15 (sin ruido completa 86,8 % frente a 88,8 %).
- **Cuánto se gana pagando más o menos** (choques en imposibles de la mejor regla): nada, 440; la mitad, 197; lo mismo, 69; vez y media, 47; el doble, 33; el triple, 14.
- **Mitad y mitad:** la regla elegida solo con los escenarios pares (`veto=-15:aborta=-39:choque=2:choque_k=2`) deja en los impares 35 choques en imposibles de 225; la elegida con todo, 34. No hay señal de que la elección esté ajustada a estos escenarios.
- **El choque imaginado por sí solo** separa choques de maniobras completadas mejor que la nota (0,91 frente a 0,89 sobre 1). En los choques que avisa, el primer aviso llega con 12,5 s de antelación de mediana (2 s o menos en 1 de cada 10).

**Una cautela nueva, vista en las trazas.** "Imposible" quiere decir que el planificador clásico no encuentra maniobra de 5 tramos o menos, no que no exista. Sin regla, estos modelos **completan el 40–47 % de los episodios etiquetados como imposibles**, casi siempre con más de 5 tramos (mediana 8 tramos y 41 s); `octava`, el 12–14 %. La regla elegida para en 765 episodios imposibles: 390 habrían chocado, 173 habrían acabado bien y 202 ni una cosa ni otra. Lo que decide el experimento son los choques, y esto no lo cambia, pero la regla también corta maniobras largas que habrían salido.

## Paso 3: la regla elegida, conducida de verdad en desarrollo (9 dic 2026)

**Es candidata: se dan las dos condiciones.** Escrito antes de ver el examen nuevo.

**a) Sustituye a `cp10_v4a` en `dev_set_v2`, en los dos bloques.**

| Bloque | `ss10_r` completa (choca) | `cp10_v4a` | Diferencia | Veredicto |
|---|---|---|---|---|
| sin ruido (1 074 posibles) | 91,1 % (4,2 %) | 91,8 % (6,1 %) | −0,7; p = 0,43; choca menos, p = 0,013 | sustituye |
| con ruido (537 posibles) | 93,1 % (2,7 %) | 93,3 % (3,0 %) | −0,2; p = 1 | sustituye |

**b) Choca en menos episodios imposibles que `ss10_cal`:** 6,1 % frente a 23,5 % de los 1 464 episodios imposibles (7 escenarios donde solo choca la nueva, 261 donde solo choca la de ahora; p < 0,001).

**Choques en los episodios imposibles, por conjunto y bloque:**

| | `ss10` sin regla | `ss10_cal` | **`ss10_r`** | `cp10_v4a` | `octava` |
|---|---|---|---|---|---|
| `dev_set_v2`, sin ruido (126) | 39,7 % | 31,7 % | **11,1 %** | 22,2 % | 6,3 % |
| `dev_set_v2`, con ruido (63) | 33,3 % | 27,0 % | **7,9 %** | 7,9 % | 4,8 % |
| `dev_borde_v1`, sin ruido (850) | 32,6 % | 23,8 % | **7,3 %** | 16,6 % | 8,6 % |
| `dev_borde_v1`, con ruido (425) | 26,1 % | 20,0 % | **2,1 %** | 6,4 % | 3,8 % |

- **Frente a `cp10_v4a`:** menos choques en imposibles en tres de las cuatro casillas (p < 0,01) e igual en la cuarta.
- **Frente a `octava`:** ninguna diferencia es significativa en ninguna casilla (p entre 0,23 y 0,63). En `dev_set_v2` queda por encima y en `dev_borde_v1` por debajo.
- **Frente a `ss10_cal` en maniobras completadas** (`dev_set_v2`): 91,1 frente a 91,1 % sin ruido y 93,1 frente a 92,9 % con ruido. Cuesta lo mismo, como exigía el presupuesto.

**Lo conducido frente a lo contado.**

- **Maniobras completadas: igual que la cuenta** en las cuatro casillas (91,1 y 93,1 % en `dev_set_v2`; 86,8 y 94,7 % en `dev_borde_v1`).
- **Choques en imposibles: 90 conducidos frente a 69 contados.** Los 21 de diferencia son episodios que la regla para y que chocan mientras frenan (21 de los 765 imposibles parados). Contando también los posibles, chocan al frenar 34 de 858 parados, 27 de ellos en `dev_borde_v1` sin ruido.
- **En `dev_borde_v1` sin ruido completa menos que la regla de ahora** (86,8 frente a 88,8 %), como avisaba la cuenta.

**Cómo para.** Casi siempre abandona a mitad de maniobra, no al empezar: en los imposibles no arranca en el 3–5 % y abandona en el 37–50 %. `cp10_v4a` reparte al revés (no arranca en el 19–22 %). En los posibles abandona en el 1,3–2,2 % en `dev_set_v2` y en el 2,4–5,2 % en `dev_borde_v1`.

**Otras condiciones** (`dev_set_v2`): sin física cambiada (`mj0`), 93,3 % y 7,9 % de choques en imposibles; con el doble de ruido (`mj1s2`), 92,6 % y 11,1 % (`cp10_v4a`: 89,2 % y 14,3 %).

**Tiempo por decisión:** 39 ms de mediana.

## Confirmación en `eval_set_v11` (9 dic 2026)

**Confirmado: se dan las dos condiciones.** Examen nuevo, usado una sola vez: 1 200 escenarios, 1 060 posibles y 140 imposibles, en `mj1`, `mj2` y `mj1s`.

**a) `ss10_r` sustituye a `cp10_v4a` en los dos bloques.**

| Bloque | `ss10_r` completa (choca) | `cp10_v4a` | Diferencia | Veredicto |
|---|---|---|---|---|
| sin ruido (2 120 posibles) | 91,7 % (4,0 %) | 90,4 % (7,5 %) | +1,3; p = 0,034; choca menos, p < 0,001 | sustituye |
| con ruido (1 060 posibles) | 94,6 % (2,4 %) | 93,0 % (5,8 %) | +1,6; p = 0,033; choca menos, p < 0,001 | sustituye (y supera) |

**b) `ss10_r` choca en menos episodios imposibles que `ss10_cal`:** 51 de 420 frente a 125 de 420 (12,1 frente a 29,8 %). Solo choca la nueva en 2 escenarios; solo la de ahora, en 76; p < 0,001.

**Choques en los episodios imposibles:**

| | `ss10_cal` | **`ss10_r`** | `cp10_v4a` | `octava` |
|---|---|---|---|---|
| sin ruido (280) | 31,4 % | **13,6 %** | 23,2 % | 10,0 % |
| con ruido (140) | 26,4 % | **9,3 %** | 17,9 % | 4,3 % |
| todo junto (420) | 29,8 % | **12,1 %** | 21,4 % | 8,1 % |

- **Frente a `cp10_v4a`:** menos, en los dos bloques (p = 0,001 y p = 0,012).
- **Frente a `octava`:** queda por encima en los dos bloques, sin que la diferencia sea significativa (p = 0,22 y p = 0,17; todo junto, 45 escenarios frente a 28, p = 0,06). **No se puede decir que la iguale.**

**Lo demás que se informa:**

- **Cuesta lo mismo que la regla de ahora:** completa 91,7 frente a 91,9 % sin ruido y 94,6 frente a 94,2 % con ruido (p = 0,46 y p = 0,39). En el total de episodios choca menos: 4,0 frente a 6,3 % y 2,4 frente a 4,2 %.
- **Frente a `octava` en maniobras completadas:** 91,7 frente a 83,3 % sin ruido y 94,6 frente a 92,3 % con ruido (la supera en los dos bloques; p < 0,001 y p = 0,002). Choques en el total: 4,0 frente a 8,0 % sin ruido y 2,4 frente a 2,6 % con ruido.
- **Cómo para:** en los imposibles no arranca en el 2–3 % y abandona en el 46–47 %. En los posibles abandona en el 3,4 % sin ruido y en el 1,3 % con ruido.
- **Parados que chocan igual al frenar:** 34 de 304 (32 de ellos sin ruido). De los 207 imposibles parados, 11.
- **Los imposibles que completa:** 126 de 420 (el 30 %); `ss10_cal`, 149; `octava`, 47. La cautela del paso 2 sigue en pie: "imposible" es "sin maniobra de 5 tramos o menos".
- **Por condición:** `mj1` 94,9 % (1,8 % de choques), `mj2` 88,5 % (6,3 %), `mj1s` 94,6 % (2,4 %).
- **Tiempo por decisión:** 40 ms de mediana.

**El pronóstico** decía mejora parcial, menos choques en imposibles que `ss10_cal` sin llegar a los de `octava`, y que la duración de la nota baja ayudaría poco. Se ha cumplido en lo que se puede comprobar: los choques en imposibles bajan a menos de la mitad y quedan algo por encima de los de `octava`, sin diferencia significativa.

## Conclusión

- **El modelo del mundo sabía que iba a chocar; no se le preguntaba.** Sin entrenar nada, parar cuando 2 de los 3 modelos imaginan un choque baja los choques en las maniobras imposibles del 29,8 al 12,1 %, al mismo precio en maniobras completadas.
- **`ss10_r` pasa a ser la mejor configuración del modelo del mundo:** sustituye a `cp10_v4a` (completa algo más y choca menos) y cierra el punto débil del experimento 31 frente a él.
- **Frente a `octava`:** completa más (8,4 puntos sin ruido, 2,4 con ruido) y en imposibles choca algo más sin que la diferencia sea significativa. `octava` sigue siendo el modelo adoptado: todo esto está medido solo en MuJoCo y con ruido blanco.
- **Lo que queda abierto:**
  - parar a mitad de maniobra no siempre evita el golpe (34 de 304 parados chocan al frenar);
  - la regla abandona maniobras largas que habrían acabado bien;
  - el precio está puesto a mano: la curva del paso 2 es lo que hay que llevar a los directores para fijar el criterio de seguridad.
- **No hay más tandas.** `eval_set_v11` está usado; el siguiente examen sin usar sería `eval_set_v12`.

## Estado (9 dic 2026): terminado y confirmado en `eval_set_v11`

- Código, análisis, tareas y pruebas escritos. Las 4 pruebas que no necesitan torch pasan en el portátil (`tests/test_parar.py`: la regla con las opciones de siempre no cambia; persistencia y choque imaginado; la cuenta con tablas coincide con la regla del examen; la elección respeta el presupuesto).
- **Prueba de funcionamiento, `12459621`: funcionó entera** (9 minutos).
  - Pasan las 6 pruebas nuevas y las 14 del modelo latente.
  - `ss10` con traza acaba igual que el `ss10` del experimento 31 en los 600 episodios de `mj1`, y `ss10_cal` igual que el suyo: el código nuevo no cambia nada de lo anterior.
  - Una regla cualquiera con todas las piezas, conducida de verdad, para en los mismos episodios y en la misma decisión que dice la cuenta sobre trazas (`comprobar.py`: de 600, no arranca en 12 y abandona en 18).
  - En las trazas hay 1 359 choques imaginados en 30 682 decisiones (cada decisión puede sumar hasta 3, uno por modelo): la señal existe y no salta todo el rato.
- **Paso 1 hecho** (pedido con "Sí, tras la prueba"): `12459663_[0-6]`, de 10:33 a 10:57.
- **Paso 2 hecho:** regla elegida con `elegir.py`, en `runs/conjunto33/regla.json`.
- **Paso 3 hecho:** `12460965_[0-1]`, `ss10_r` en los dos conjuntos de desarrollo (`cluster/tareas/lat33_dev.txt`). Es candidata.
- **Paso 4 hecho:** `12461211` genera `eval_set_v11` (`lat33_v11.txt`) y, encadenado, `12461212_[0-5]` examina `ss10_r`, `ss10_cal`, `cp10_v4a` y `octava` (`lat33_conf.txt`). **`eval_set_v11` queda usado.**
- El código está ya en la carpeta principal del CESGA (sincronizada el 9 dic, sin nada corriendo).

## Uso

```bash
# prueba de funcionamiento (unos 40 minutos: las pruebas del modelo latente tardan 22)
sbatch --job-name=lat33p --time=02:00:00 --export=ALL,TAREAS=cluster/tareas/lat33_prueba.txt cluster/lote.sbatch
# 1. grabar las trazas y las referencias en dev_borde_v1
sbatch --job-name=lat33t --array=0-6 --export=ALL,TAREAS=cluster/tareas/lat33_trazas.txt cluster/lote.sbatch
# 2. elegir la regla (en el portátil, con los exámenes traídos)
uv run python experiments/33_latente_parar/elegir.py --ruta runs/conjunto33/ss10t --out runs/conjunto33/regla.json
```

```bash
# 3. conducir con la regla elegida en desarrollo
sbatch --job-name=lat33d --time=01:00:00 --array=0-1 --export=ALL,TAREAS=cluster/tareas/lat33_dev.txt cluster/lote.sbatch
# 4. generar el examen nuevo y confirmar (una sola vez)
J=$(sbatch --parsable --job-name=lat33v --export=ALL,TAREAS=cluster/tareas/lat33_v11.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=lat33c --array=0-5 --export=ALL,TAREAS=cluster/tareas/lat33_conf.txt cluster/lote.sbatch
```

Los exámenes de `ss10t` y `ss10_r` quedan en `runs/conjunto33/`; los de las referencias, en sus carpetas de siempre (`runs/conjunto31/ss10_cal`, `runs/conjunto27/cp10_v4a`, `runs/fisica20/octava`).
