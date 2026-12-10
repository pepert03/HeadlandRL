# Experimento 35 · Recalibrar el aviso de choque en una física nueva

**Pregunta:** en la ladera, la regla de parar del experimento 33 abandona maniobras que el modelo sabe hacer. ¿Basta con recalibrar su aviso de choque con unos minutos de conducción grabada en esa física, para recuperar esas maniobras sin estropear nada donde la regla ya funcionaba?

**De dónde sale.** Del experimento 34. Pedido el 9 dic 2026 con "Sí, prepáralo", en respuesta a "¿Preparo un experimento para recalibrar la regla de parar en una física nueva?".

## Qué se sabe antes de empezar (todo en `dev_set_v2`)

- **El modelo:** `ss10_r`, los tres modelos del mundo del experimento 31 con la regla del experimento 33. La regla para en dos casos:
  - por la nota que imaginan los modelos: no arranca si queda por debajo de −12, abandona si cae por debajo de −42;
  - por el aviso de choque: si **2 de los 3 modelos** imaginan que la orden acaba en choque durante **2 decisiones seguidas**.
- **En la ladera la regla cuesta 8,6 puntos.** Sin ella, `ss10` completa el 90,9 % de las maniobras posibles; con ella, el 82,3 %. En campo cuesta 1,5 puntos (94,8 frente a 93,3 %).
- **Lo que salta es el aviso de choque.** En 61 de los 64 abandonos de maniobras posibles en la ladera son 2 modelos imaginando un choque 2 decisiones seguidas. Los modelos imaginan un choque en el 0,9 % de las decisiones en la ladera y en el 0,3–0,5 % en campo. La nota apenas baja (mediana 25,5 frente a 29,9).
- **Dos de cada tres de esos avisos son falsos.** De los 64 abandonos, sin la regla 44 se habrían completado y 14 habrían chocado.
- **La regla sirve donde se eligió.** En las maniobras imposibles de la ladera, con regla choca en el 12,7 %; sin ella, en el 39,7 %.
- **Reajustar el modelo con registros (experimento 34) no lo arregla.** Mejoraba en la ladera solo porque el aviso saltaba menos, y entonces chocaba más en campo.

## Qué se construye (fijado el 9 dic 2026, antes de lanzar)

**La idea.** Al llegar a un terreno nuevo, el vehículo hace unas maniobras de calibración. En ellas la regla no actúa, pero se apunta lo que habría avisado. Con eso se ajusta cuántos modelos tienen que imaginar un choque (m, de 1 a 3) y durante cuántas decisiones seguidas (k, de 1 a 8), o se quita el aviso. La nota (−12 y −42) no se toca. En un vehículo de verdad, esas maniobras se harían con una persona lista para parar.

**Las trazas.** `ss10` sin regla conduce 180 minutos en cada física, en escenarios de la biblioteca de entrenamiento (no del examen), con ruido de sensores nominal. Se graba la nota y el aviso de cada decisión, y cómo acaba cada episodio (`registrar.py` del experimento 34, ahora con `traza=1`). Las físicas son cinco:

| Física | Para qué |
|---|---|
| `campo` (terreno de siempre, niveles 1 a 2) | la referencia, y comprobar que no estropea |
| `mjl` (ladera) | donde la regla cae |
| `mjlr` (ladera con los actuadores con fallos) | **la apartada:** nunca se ha examinado con ningún modelo |
| `mjb` (barro), `mjr` (actuadores) | comprobar que no estropea donde la regla ya funcionaba |

**Dos formas de recalibrar** (`calibrar.py`, sobre los primeros 30 o 180 minutos de trazas de esa física):

| Variante | Qué usa | Qué regla elige |
|---|---|---|
| `r1` (con resultados) | si cada maniobra de calibración se completó o chocó | la que más choques habría evitado sin perder más maniobras completadas, en proporción, que la regla actual en campo |
| `r2` (sin resultados) | solo lo que imaginan los modelos | la que más veces habría parado sin parar más, en proporción de episodios, que la regla actual en campo |

- **Empates:** en `r1`, la que menos pierde y después la que más para; en `r2`, la que pide más modelos y más decisiones seguidas. Si ni la nota sola cabe en lo de campo, la que menos pierde (`r1`) o menos para (`r2`).
- **La referencia de campo** se mide siempre con los 180 minutos de trazas de campo, la regla actual (2, 2) y el mismo programa.
- **"Evitado" es optimista:** un choque en el que la regla habría parado antes cuenta como evitado, como en el experimento 33.
- Salen 20 reglas: 4 variantes (`r1_30`, `r1_180`, `r2_30`, `r2_180`) × 5 físicas. Cada una se examina en su física.

**Exámenes** en `dev_set_v2`, todos conducidos:

- **Con regla recalibrada:** `c35_<variante>` en cada física, sin ruido y con ruido. En campo: `mj1`, `mj2` y `mj1s`.
- **Referencias en la física apartada:** `ss10_r`, `cp10_v4a` y `octava` en `mjlr` y `mjlrs`.
- **Sin regla de parar:** `sr_ss10` en todas las físicas.

## Reglas (fijadas el 9 dic 2026, antes de lanzar)

- **Criterios de siempre**, escenario a escenario (McNemar exacto), frente a `ss10_r` con la regla sin recalibrar:
  - **supera:** completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05;
  - **no llega:** completa menos con p < 0,05;
  - **sustituye:** no "no llega", no queda más de 2 puntos por debajo y no choca más con p < 0,05.
- **Bloques:** cada física, sin ruido y con ruido. En campo, como siempre: `mj1` + `mj2`, y `mj1s`.
- **Una variante "sirve" si cumple las tres cosas:**
  1. **en la ladera mejora:** supera en un bloque, y en el otro ni "no llega" ni choca más con p < 0,05;
  2. **en la física apartada no empeora:** en ninguno de los dos bloques "no llega" ni choca más con p < 0,05;
  3. **no estropea:** sustituye a `ss10_r` en los dos bloques de campo, de barro y de actuadores.
- **P1 (decide) · ¿Alguna variante sirve?**
- **P2 · ¿Hace falta saber cómo acabaron las maniobras de calibración?** `r2` frente a `r1`: si `r2_30` sirve, no.
- **P3 · ¿Bastan 30 minutos?** Las variantes de 30 frente a las de 180.
- **Candidato:** entre las que sirven, la que más maniobras completa en la ladera, sumando los dos bloques. Si dos quedan a menos de medio punto, la de menos minutos; si empatan, `r2`.
- **Confirmación:** una sola vez, en `eval_set_v12` (semilla 2039, construido en el experimento 34 y sin usar), en ladera, física apartada y campo, con las reglas calibradas en las trazas (no se recalibra con el examen). **Decide lo mismo:** que cumpla 1, 2 y, en campo, 3. Se informa frente a `sr_ss10`, `cp10_v4a` y `octava`.
- **Se informa además:**
  - qué regla elige cada variante en cada física, y qué habría hecho con las trazas;
  - choques en las maniobras imposibles, frente a `ss10_r` y frente a `sr_ss10`;
  - cuántos abandonos son por la nota y cuántos por el aviso.
- **Si ninguna sirve,** la conclusión es que recalibrar el aviso con trazas así no basta, y se dice cuál de las tres condiciones falla. `eval_set_v12` no se toca. **No hay más tandas.**
- **Adoptar:** no se adopta ningún modelo con este experimento. `octava` sigue siendo el adoptado.

**Pronóstico, escrito antes:**

- En la ladera, `r1` aflojará el aviso (más decisiones seguidas, o los 3 modelos). Recuperará entre la mitad y dos tercios de los 8,6 puntos, y chocará más en las imposibles que `ss10_r`.
- En campo, barro y actuadores, `r1` dejará la regla casi igual.
- `r2` aflojará más, porque en la ladera también hay más choques de verdad, y quedará cerca de no tener regla.
- Con 30 minutos (unos 80 episodios, con 3 o 4 choques) la elección de `r1` será ruidosa.
- P1: algo más probable que sí que que no.

## Cautelas (escritas antes de lanzar)

- **La ladera ya se ha mirado:** el diagnóstico del experimento 34 es lo que motiva este. Por eso la física apartada (`mjlr`) entra en la condición que decide.
- **Las maniobras de calibración se conducen sin regla.** Un vehículo de verdad necesitaría a alguien listo para parar, o maniobras sin riesgo.
- **`r1` usa si la maniobra se completó o chocó.** No es una etiqueta del vehículo ni del terreno, pero es un resultado. `r2` no usa nada de eso.
- **Las trazas son de escenarios de la biblioteca,** todos posibles: no hay maniobras imposibles con las que calibrar. Lo que protege en las imposibles solo se ve en el examen.
- **"Evitado" es optimista:** frenando aún se puede chocar (en el experimento 33, 34 de 304 paradas chocaron frenando).
- **Las comparaciones son de pocos escenarios:** 63 imposibles en `dev_set_v2`.
- **Solo se recalibra el aviso,** no la nota: en la ladera la nota apenas para.
- **Las físicas las he definido yo,** todo sigue siendo MuJoCo y el ruido es blanco.
- **`dev_set_v2` está muy usado** con estos modelos.
- **Coste:** 5 grabaciones de 180 minutos de conducción (minutos de CESGA cada una), 20 exámenes con regla recalibrada (unos 5 minutos cada uno) y las referencias (`octava`, unos 20 minutos por condición). No se entrena nada.

## Resultado (9 dic 2026)

**Las trazas** (180 minutos sin regla en cada física, unos 460 episodios):

| Física | Completa | Choca | La regla actual habría parado | Habría perdido (completadas) |
|---|---|---|---|---|
| Campo | 96,2 % | 1,5 % | 3,4 % | 1,8 % |
| Ladera | 92,8 % | 3,9 % | 10,5 % | 7,5 % |
| Apartada | 90,8 % | 5,3 % | 14,8 % | 10,3 % |
| Barro | 97,7 % | 1,4 % | 3,2 % | 2,0 % |
| Actuadores | 95,3 % | 1,3 % | 3,5 % | 1,4 % |

**Las reglas que eligió cada variante:** (m, k) = m modelos imaginando un choque k decisiones seguidas; (0, 1) = sin aviso; la actual es (2, 2).

| Variante | Campo | Ladera | Apartada | Barro | Actuadores |
|---|---|---|---|---|---|
| `r1_30` | (2, 2) | (2, 5) | sin aviso | sin aviso | (2, 2) |
| `r1_180` | (3, 1) | (3, 4) | sin aviso | (2, 3) | (2, 2) |
| `r2_30` | (3, 2) | (3, 8) | (3, 8) | (3, 1) | (2, 5) |
| `r2_180` | (1, 6) | (3, 3) | (2, 8) | (2, 2) | (1, 8) |

- **En las físicas donde la regla ya funcionaba, la elección es inestable.** Con 30 minutos hay 0 a 3 choques en las trazas, y `r1` acaba eligiendo por los empates.
- **Ejemplo:** en campo, con 180 minutos, `r1` no elige la regla actual por un solo episodio. Pierde 8 de 445 completadas (1,80 %) y la referencia, 8 de 457 (1,75 %).

**Maniobras posibles completadas en `dev_set_v2`** (entre paréntesis, % de escenarios en que choca; después, % de imposibles en que choca):

| Modelo | Ladera | Ladera con ruido | Apartada | Apartada con ruido | Campo (`mj1`+`mj2`) |
|---|---|---|---|---|---|
| `ss10_r` (regla actual) | 82,3 (6,7) · 12,7 | 82,1 (7,8) · 20,6 | 78,8 (7,5) · 17,5 | 79,0 (6,8) · 15,9 | 91,1 (4,2) · 11,1 |
| `c35_r1_30` | 88,1 (8,5) · 33,3 | 86,6 (8,8) · 36,5 | 87,3 (10,7) · 41,3 | 88,6 (9,8) · 39,7 | 91,1 (4,2) · 11,1 |
| `c35_r1_180` | 89,2 (9,2) · 39,7 | 87,5 (9,7) · 42,9 | 87,3 (10,7) · 41,3 | 88,6 (9,8) · 39,7 | 91,8 (5,2) · 21,4 |
| `c35_r2_30` | 89,9 (9,2) · 39,7 | 88,5 (9,5) · 42,9 | 87,2 (10,7) · 41,3 | 88,6 (9,8) · 39,7 | 92,1 (6,3) · 31,7 |
| `c35_r2_180` | 88,8 (9,0) · 39,7 | 87,0 (9,5) · 41,3 | 86,0 (11,0) · 41,3 | 88,5 (9,8) · 39,7 | 90,2 (4,2) · 14,3 |
| `sr_ss10` (sin regla) | 90,9 (9,5) · 39,7 | 89,8 (9,8) · 42,9 | 88,6 (11,5) · 46,0 | 89,6 (10,3) · 42,9 | 92,8 (7,3) · 39,7 |
| `cp10_v4a` | 87,2 (9,8) · 25,4 | 87,5 (9,8) · 22,2 | 86,0 (12,7) · 30,2 | 86,4 (11,2) · 25,4 | 91,8 (6,1) · 22,2 |
| `octava` | 73,4 (15,8) · 12,7 | 79,0 (12,7) · 12,7 | 68,7 (18,5) · 19,0 | 76,0 (14,7) · 19,0 | 81,2 (8,6) · 6,3 |

**Las preguntas, con las reglas fijadas:**

- **P1 (decide) · ¿Alguna variante sirve? No.**
  - **Condición 1 (mejorar en la ladera): ninguna la cumple.** Las cuatro recuperan maniobras: de 4,5 a 7,6 puntos, p < 0,001 en todos los bloques. Pero chocan en más escenarios (p entre 0,001 y 0,04). La única excepción es `r1_30` con ruido, que supera; sin ruido choca más (p = 0,013).
  - **Condición 2 (no empeorar en la física apartada): ninguna la cumple.** Las cuatro completan de 7 a 10 puntos más, pero chocan más en los dos bloques (p < 0,001).
  - **Condición 3 (no estropear): ninguna la cumple.**
    - `r1_30` deja campo y actuadores exactamente igual, pero en el barro quita el aviso y choca más (p < 0,001).
    - `r1_180` choca más en campo sin ruido (p = 0,001).
    - `r2_30` choca más en campo, barro y actuadores.
    - `r2_180` choca más con los actuadores sin ruido (p = 0,02).
- **Candidato: ninguno.** `eval_set_v12` sigue sin usar.
- **P2 · ¿Hace falta saber cómo acabaron?** Las dos formas acaban igual en la ladera y en la apartada. Las dos recuperan maniobras a cambio de choques, y `r2` afloja algo más.
- **P3 · ¿Bastan 30 minutos?** Con 180 minutos tampoco sirve ninguna. En la ladera, la diferencia entre 30 y 180 minutos es de un punto.
- **Dónde está el choque de más: en las maniobras imposibles.**
  - En la ladera, `ss10_r` choca en el 12,7 % de las imposibles. Las recalibradas, en el 33–40 %: lo mismo que sin regla (39,7 %).
  - En las posibles chocan lo mismo que `ss10_r`.
  - Las recalibradas empatan con `cp10_v4a` en completadas y choques, y superan a `octava` en todo salvo en las imposibles.

## Diagnóstico, hecho después (9 dic 2026): en la ladera el aviso no separa

**Esto no estaba en las reglas y no decide nada.** Con las trazas de `c35_r2_30`, cuyo aviso casi nunca salta, se puede contar qué habría hecho cada variante del aviso en los escenarios del examen:

| Aviso (m, k) | Campo (`mj1`): pierde / evita en imposibles | Ladera: pierde / evita en imposibles | Apartada: pierde / evita en imposibles |
|---|---|---|---|
| (2, 2), el actual | 4 / 12 | 41 / 18 | 45 / 19 |
| (2, 4) | 1 / 3 | 18 / 9 | 19 / 10 |
| (3, 2) | 0 / 1 | 16 / 8 | 12 / 11 |
| (3, 4) | 0 / 0 | 4 / 0 | 5 / 1 |

"Pierde" son maniobras posibles completadas que el aviso habría parado; "evita", choques en imposibles que habría parado antes de chocar.

- **En campo el aviso separa bien:** por cada maniobra posible que pierde, evita 3 choques en las imposibles.
- **En la ladera y en la apartada es al revés:** pierde 2 posibles por cada choque que evita, con cualquier ajuste. Ninguna variante queda donde hace falta.
- **Mover el umbral solo desplaza a lo largo de esa curva.** O se recuperan maniobras y se pierde la protección, o al revés. Por eso ninguna recalibración cumple la regla.
- **Lo que falla es la imaginación del choque en una pendiente.** Los modelos imaginan choques tanto en maniobras que acaban bien como en las que acaban mal. Para separarlos haría falta un modelo del mundo que haya visto choques en esa física.
- **Los registros del experimento 34 casi no tenían choques** (2,2 %), y las maniobras de calibración de aquí, ninguna imposible. Eso explica que no bastaran.

## Conclusión (9 dic 2026)

1. **Recalibrar el aviso de choque con maniobras grabadas no funciona.** Ninguna de las cuatro formas cumple las reglas: recuperan las maniobras posibles que la regla abandonaba en la ladera (de 4,5 a 7,6 puntos), pero vuelven a chocar en las imposibles como si no hubiera regla. No hay candidato y no se confirma nada.
2. **La causa:** en una pendiente que no ha visto, la imaginación del choque no distingue las maniobras que acabarán bien de las que acabarán mal. Ningún umbral lo arregla.
3. **Lo que sí sale:** con el aviso aflojado, el modelo del mundo en la ladera empata con el modelo con filtro (`cp10_v4a`) y supera con claridad a `octava` en maniobras y en choques totales, aunque choca más que `octava` en las imposibles.
4. `octava` sigue siendo el modelo adoptado.

**Mi pronóstico, comparado:**

- **Acerté** en que recuperaría maniobras a cambio de choques en las imposibles, y en que `r2` aflojaría más.
- **Me quedé corto en lo recuperado:** dije entre la mitad y dos tercios, y fue de la mitad a casi todo.
- **Fallé en P1:** dije que era algo más probable que sirviera.

**Lo que queda abierto:**

- **Un aviso que separe en terreno nuevo** necesita que el modelo del mundo aprenda de choques en ese terreno: registros con fallos, o entrenarlo allí (el techo del experimento 34 chocaba en el 1,5 %, pero olvidaba el campo).
- **El criterio de seguridad sigue pendiente con los directores.** Cuántas maniobras posibles vale la pena perder por cada choque evitado en las imposibles es lo que decidiría entre `ss10_r` y una regla aflojada.

## Estado (9 dic 2026): terminado, sin candidato

- **Prueba de funcionamiento `12476778`:** pasó.
- **Lanzado a las 21:23** (pedido con "Sí, lánzalo"): trazas `12478014_[0-4]`, calibración `12478015`, exámenes `12478016_[0-19]`, referencias `12478017_[0-4]`. Todo completado a las 21:51.
- **`eval_set_v12`:** sin usar.
- **Código que queda:**
  - `calibrar.py` y `tareas.py` en esta carpeta;
  - `registrar.py` del experimento 34, que guarda trazas con `traza=1`;
  - condiciones `mjlr` y `mjlrs` en `examen.sh`;
  - `configs/reg_campo.yaml` y `configs/reg_mjlr.yaml`;
  - `tests/test_regla_fisica.py`.

## Uso

```bash
python experiments/35_regla_fisica_nueva/tareas.py        # prueba, trazas, calibracion y referencias
sbatch --job-name=lat35p --time=01:00:00 --export=ALL,TAREAS=cluster/tareas/lat35_prueba.txt cluster/lote.sbatch
# trazas -> calibracion (escribe lat35_examenes.txt) -> examenes; referencias aparte
sbatch --job-name=lat35t --array=0-4 --export=ALL,TAREAS=cluster/tareas/lat35_trazas.txt cluster/lote.sbatch
sbatch --job-name=lat35c --dependency=afterok:<trazas> --export=ALL,TAREAS=cluster/tareas/lat35_calibra.txt cluster/lote.sbatch
sbatch --job-name=lat35e --array=0-19 --dependency=afterok:<calibracion> --export=ALL,TAREAS=cluster/tareas/lat35_examenes.txt cluster/lote.sbatch
sbatch --job-name=lat35r --array=0-4 --export=ALL,TAREAS=cluster/tareas/lat35_refs.txt cluster/lote.sbatch
# confirmacion, si hay candidato
python experiments/35_regla_fisica_nueva/tareas.py --candidato r1_30
```

Las trazas quedan en `runs/latente35/trazas/<física>/`, las reglas en `runs/latente35/reglas/<variante>_<física>.json` y los exámenes en `runs/conjunto35/c35_<variante>/`.
