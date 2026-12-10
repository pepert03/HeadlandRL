# Experimento 16 · Modelo del mundo híbrido (vía 1)

**Pregunta:** ¿puede el vehículo aprender por sí mismo, sin etiquetas, la parte de su movimiento que el modelo escrito a mano no explica, saber cuánto fiarse de lo que imagina, y con eso completar más maniobras y chocar menos cuando la dinámica no es la prevista?

**De dónde sale.** Es la vía 1 de la revisión del 25 de noviembre (`docs/reporting.md`). El mejor modelo imagina con un simulador escrito a mano. Lo único aprendido sin etiquetas que le suma maniobras es una corrección lineal que ajusta mientras conduce (+3,3 puntos en la condición más dura, 17 de noviembre). Con dinámica desconocida pierde 2–3 puntos y pasa de chocar en el 0,2 % de los escenarios al 1–2 %; con el doble de dinámica desconocida, la quinta ronda bajaba al 82,6 % y chocaba en el 8 %.

**Estado (26 nov 2026):** parte A (el techo) hecha: solo hay margen con dinámica desconocida ×1,5 y ×2, y es sobre todo de choques. Parte B hecha, con resultado negativo: ninguna de las variantes cumple el criterio fijado. La base aprendida reduce los choques con dinámica ×1,5 (del 3,7 % al 1,7 %) pero no completa más maniobras y pierde 2,4 puntos con ruido de sensores; dar incertidumbre a la corrección vuelve al planificador demasiado prudente. El examen no se ha tocado. Parte D (incertidumbre de la posición): hecha, con resultado negativo; imaginar con 3 cm de error de posición o adelantar el retraso no reduce los choques con errores de GPS. Partes C y D sin empezar.

## Qué imagina hoy el mejor modelo

- **Física escrita a mano** (`SimLote`): bicicleta, actuadores de primer orden, cambio de marcha y huella completa.
- **Un filtro de partículas** que identifica 10 números del vehículo con ecuaciones que ya conoce (4 del vehículo, 5 efectos y el retardo).
- **Una corrección lineal de 7 coeficientes** ajustada en cada episodio al error de predicción a un paso (`FiltroVehiculo.residuo`). Solo corrige el desplazamiento y el giro, no cómo responden el volante ni la velocidad.
- **5 vehículos imaginados** (el más probable y 4 muestras del filtro), y la nota de cada candidata es la media.
- **Lo que no tiene:** nada aprendido antes de conducir, ninguna medida de cuánto fiarse de la corrección ni del ruido, y ninguna idea de que su posición puede estar equivocada.

## Plan

| Parte | Qué | Entrena algo |
|---|---|---|
| **A. El techo** | Cuánto ganaría el planificador con un modelo interno perfecto | No |
| **B. El modelo híbrido** | La física más una red pequeña que predice lo que la física no explica, a partir del historial reciente, y que da su incertidumbre. Se entrena sin etiquetas (predecir el estado siguiente) y se mide prediciendo dinámicas que no ha visto | Sí |
| **C. Dentro del planificador** | Imaginar con el modelo híbrido en lugar del filtro y la corrección lineal. Se elige con el conjunto de desarrollo y se confirma una vez en un examen | No |
| **D. Incertidumbre de la posición** | Que el planificador deje más margen cuando sabe menos (errores de GPS, parte C1 del experimento 14) | Por decidir |

Los criterios de cada parte se fijan antes de lanzarla. Los de la parte A están abajo; los de B–D se fijarán cuando se sepa cuánto margen hay.

## Parte A · El techo (fijado el 26 nov 2026, antes de lanzar)

**Qué es.** Con `techo=1`, el planificador imagina con el vehículo real y toda su dinámica: la no modelada y también la reservada, que nadie conoce. No usa la corrección aprendida. Si hay sacudidas del rumbo, que son al azar, las imagina 5 veces. Todo lo demás es la octava ronda: mismas políticas, mismos sensores (con ruido, la imaginación parte del estado medido) y el filtro sigue dando el vehículo a las políticas.

- **Conjunto:** `data/eval/dev_set_v2.json` (537 posibles de 600). El examen no se toca.
- **Condiciones:** `base`, `reservada` (dinámica desconocida ×1), `reservada15` (×1,5), `reservada2` (×2) y `ambas` (×1 con ruido de sensores).
- **Modelos:** `octava` y `octava` con `techo=1`.
- **Medidas:** maniobras posibles completadas y escenarios con choque, comparadas escenario a escenario (McNemar exacto).
- **"Hay margen" en una condición:** el techo gana al menos **1,5 puntos** con p < 0,05, o choca en menos escenarios con p < 0,05.
- **Cómo se lee:**
  - Margen en `reservada` o en `ambas`: el objetivo de las partes B y C es recuperar al menos la mitad en esas condiciones.
  - Margen solo con ×1,5 o ×2: la vía 1 se mide como aguante ante una dinámica más fuerte, y se dice así.
  - Sin margen en ninguna: en este simulador el modelo de la dinámica no es lo que limita. La vía 1 se reorienta a la parte D o se pasa a la vía 2.
- **Lo que el techo no dice:**
  - Es un modelo perfecto de la dinámica desconocida que escribimos nosotros. No dice nada del vehículo real.
  - Las políticas siguen recibiendo el vehículo del filtro y no se han reentrenado.
  - Con ruido de sensores, la posición de partida sigue siendo la medida.
- **Comprobado con pruebas** (`tests/test_rollout.py`): `SimLote` con la dinámica reservada reproduce el entorno paso a paso, y lo que el planificador imagina con `techo=1` es lo que ocurre.

### Resultado (26 nov; `analizar_techo.py`)

Conjunto de desarrollo, 537 posibles de 600. Maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Condición | `octava` | `techo` | Diferencia | Solo acierta el techo / solo la octava (p) | Solo choca el techo / solo la octava (p) | Hay margen |
|---|---|---|---|---|---|---|
| `base` | 93,1 % (0,3 %) | 94,0 % (0,0 %) | +0,9 | 12 / 7 (0,36) | 0 / 2 (0,5) | no |
| `reservada` (×1) | 91,4 % (1,2 %) | 92,6 % (0,2 %) | +1,1 | 18 / 12 (0,36) | 1 / 7 (0,07) | no |
| `reservada15` (×1,5) | 88,1 % (3,7 %) | 91,1 % (0,2 %) | **+3,0** | 29 / 13 (0,02) | 1 / 22 (< 0,0001) | **sí** |
| `reservada2` (×2) | 83,1 % (4,8 %) | 88,5 % (0,7 %) | **+5,4** | 35 / 6 (< 0,0001) | 3 / 28 (< 0,0001) | **sí** |
| `ambas` (×1 y ruido) | 91,4 % (1,8 %) | 92,6 % (0,8 %) | +1,1 | 19 / 13 (0,38) | 3 / 9 (0,15) | no |

- **Criterio: solo hay margen con dinámica desconocida más fuerte.** La vía 1 se mide a partir de aquí como aguante ante ×1,5 y ×2.
- **Con la dinámica desconocida de siempre (×1), el modelo de hoy está cerca del techo:** un modelo perfecto daría 1,1 puntos (no significativo) y bajaría los choques de 7 escenarios a 1 (p = 0,07).
- **Con ×1,5 y ×2 el margen es sobre todo de seguridad:** de chocar en el 3,7 % y el 4,8 % de los escenarios a hacerlo en el 0,2 % y el 0,7 %, y 3,0 y 5,4 puntos más de maniobras.
- **Ni un modelo perfecto recupera todo:** con ×2 el techo completa el 88,5 %, 5,5 puntos menos que con perturbaciones medias. Eso ya no es del modelo: las políticas no saben hacer la maniobra con esa dinámica.
- **Objetivo para las partes B y C** (la mitad del margen): con ×2, al menos 2,7 puntos más y no más del 2,7 % de escenarios con choque; con ×1,5, al menos 1,5 puntos más y no más del 2,0 %. Sin perder con ×1 ni con `base`.
- **Comprobación de que todo se repite:** la octava da en `base` y `ambas` exactamente lo mismo que en el experimento 15 (93,1 % y 91,4 %).
- **En las maniobras de 4 o 5 tramos** (59 escenarios) el techo completa entre 5 y 7 puntos más en todas las condiciones (por ejemplo 66,1 % frente a 61,0 % en `base`); con 59 escenarios no se distingue del azar.

### De dónde sale el margen (26 nov; `por_efecto.py`, descriptivo)

La dinámica reservada de cada escenario sale de su semilla, así que se sabe qué efectos tenía activos cada uno sin ejecutar nada. Con ×2, cuánto cambia la octava cuando cada efecto está activo (con los demás fijos, en puntos):

| Efecto | La corrección de hoy lo cubre | Completar | Chocar |
|---|---|---|---|
| Tope de giro más corto a un lado | no | **−12,1** | +2,8 |
| Volante con velocidad limitada | no | **−7,8** | +1,6 |
| Sacudidas del rumbo | no (es azar) | −5,0 | +1,9 |
| Ruedas descentradas | sí | −0,8 | −0,4 |
| Deriva lateral | sí | +1,8 | −1,3 |
| Avanza más de lo que marcan las ruedas | sí | +2,7 | **+7,0** |

- **Lo que cuesta maniobras es lo que la corrección de hoy no puede describir:** cómo responde el volante (tope y velocidad).
- **Lo que hace chocar es avanzar de más,** que la corrección sí describe: choca en el 8,4 % de los escenarios con ese efecto y en el 1,3 % sin él. La corrección tarda 2 s en empezar y parte de "no hay error"; mientras tanto el planificador imagina con plena confianza.
- De ahí las dos piezas de la parte B: que la imaginación refleje lo que aún no se sabe, y una corrección que también alcance al volante y a la velocidad.

## Parte B · El modelo híbrido (fijado el 26 nov 2026, antes de lanzar cada variante)

Cada variante es la octava ronda con una pieza más:

| Variante | Qué añade | Entrena algo |
|---|---|---|
| `inc` | **Incertidumbre de la corrección de hoy.** Cada vehículo imaginado (menos el primero) lleva una muestra de los 7 coeficientes en lugar de su media; antes de tener datos, una muestra de la distribución a priori (`res_muestras=1`) | No |
| `hib` | **Corrección con una base aprendida.** Una red pequeña, entrenada antes de conducir y sin etiquetas con perturbaciones generadas al azar (distintas de las reservadas), da las funciones sobre las que se ajustan los coeficientes mientras se conduce. Corrige también la respuesta del volante y de la velocidad | Sí |
| `hib_inc` | Las dos cosas | Sí |

**Elección con el conjunto de desarrollo** (`dev_set_v2`, 5 condiciones):

- **Objetivo (la mitad del margen):** con `reservada2`, al menos 2,7 puntos más que la octava y como mucho un 2,7 % de escenarios con choque; con `reservada15`, al menos 1,5 puntos más y como mucho un 2,0 %.
- **No estropear lo normal:** en `base`, `reservada` y `ambas`, no perder más de 1 punto ni chocar en más escenarios con p < 0,05.
- **Pasa al examen** la variante que cumpla el objetivo en `reservada2` o en `reservada15` sin estropear lo normal. Si hay varias, la de más maniobras completadas de media entre las dos; a menos de 0,5 puntos, la más sencilla (`inc`, `hib`, `hib_inc`, por este orden).
- **Media victoria:** si solo cumple la parte de los choques en las dos condiciones sin perder más de 1 punto de maniobras, se dice "recupera la seguridad" y pasa igualmente.
- **Si ninguna cumple:** resultado negativo, sin tocar el examen.

**Confirmación en el examen** (`eval_set_v3`, 1 200 escenarios; no se ha usado para esta pregunta), una sola vez y solo la elegida, frente a la octava:

- **Cumple** si con `reservada2` o `reservada15` gana al menos 1,5 puntos con p < 0,05 o choca en menos escenarios con p < 0,05 (McNemar exacto).
- **Y no estropea lo normal:** en `base`, `reservada` y `ambas` no pierde más de 1 punto, y el límite superior del 95 % de la diferencia de choques queda por debajo de 1 punto (como en la réplica del experimento 15).

### Resultado de `inc` (26 nov; `analizar_techo.py --modelo inc`): no cumple

Conjunto de desarrollo, 537 posibles de 600:

| Condición | `octava` | `inc` | Diferencia (p) | Choques, `octava` → `inc` | 4 o 5 tramos, `inc` frente a `octava` |
|---|---|---|---|---|---|
| `base` | 93,1 % | 92,6 % | −0,6 (0,58) | 0,3 → 0,3 % | 59,3 % frente a 61,0 % |
| `reservada` (×1) | 91,4 % | 88,8 % | **−2,6 (0,009)** | 1,2 → 1,3 % | 45,8 % frente a 61,0 % |
| `reservada15` (×1,5) | 88,1 % | 85,8 % | −2,2 (0,07) | 3,7 → 2,8 % | 40,7 % frente a 54,2 % |
| `reservada2` (×2) | 83,1 % | 82,5 % | −0,6 (0,77) | 4,8 → 3,3 % | 40,7 % frente a 44,1 % |
| `ambas` (×1 y ruido) | 91,4 % | 88,1 % | **−3,4 (0,0005)** | 1,8 → 1,3 % | 44,1 % frente a 62,7 % |

- **No cumple el objetivo:** con ×1,5 y ×2 no completa más, y los choques bajan algo (9 escenarios frente a 14 y 9 frente a 18, sin significación) pero no hasta el 2,0 % y el 2,7 % pedidos.
- **Estropea lo normal:** pierde 2,6 y 3,4 puntos con la dinámica desconocida de siempre, casi todo en maniobras de 4 o 5 tramos (46 % frente a 61 %).
- **Por qué:** los vehículos imaginados dejan de estar de acuerdo. Las distribuciones a priori de la corrección se fijaron a mano el 17 de noviembre (por ejemplo, un 15 % de error de avance por metro) y son anchas para lo que de verdad ocurre con ×1. En una maniobra larga casi nunca acaban bien los cinco vehículos, y el planificador prefiere parar. Es el mismo patrón que puntuar con el peor caso (17 de noviembre).
- **Qué se aprende:** la incertidumbre solo ayuda si tiene el tamaño correcto. Dicha a ojo, vuelve tímido al planificador.

### Resultado de `hib` (26 nov): no cumple, y destapa un fallo de implementación

Conjunto de desarrollo, 537 posibles de 600:

| Condición | `octava` | `hib` | Diferencia (p) | Choques, `octava` → `hib` | Solo choca `hib` / solo `octava` (p) |
|---|---|---|---|---|---|
| `base` | 93,1 % | 93,1 % | 0,0 (1) | 0,3 → 0,5 % | 1 / 0 (1) |
| `reservada` (×1) | 91,4 % | 90,9 % | −0,6 (0,61) | 1,2 → 1,0 % | 1 / 2 (1) |
| `reservada15` (×1,5) | 88,1 % | 88,1 % | 0,0 (1) | **3,7 → 1,7 %** | 0 / 12 (0,0005) |
| `reservada2` (×2) | 83,1 % | 84,2 % | +1,1 (0,26) | 4,8 → 3,3 % | 6 / 15 (0,08) |
| `ambas` (×1 y ruido) | 91,4 % | 83,4 % | **−8,0 (< 0,0001)** | 1,8 → 1,7 % | 7 / 8 (1) |

- **No cumple:** con ×1,5 baja los choques a menos de la mitad (cumple esa parte del objetivo), pero no completa más; con ×2 se queda en +1,1 puntos y un 3,3 % de choques (se pedían 2,7 puntos y un 2,7 %).
- **Con ruido de sensores pierde 8 puntos.** Causa, encontrada después: la regresión nueva usaba la tolerancia sin ruido, mientras que la corrección de hoy usa la del filtro, que se ensancha con el ruido declarado de los sensores. Con ruido, la regresión nueva ajustaba el ruido. "Sin red es exactamente la corrección de hoy" solo se había comprobado sin ruido.
- **Corregido:** `Base.posterior(..., var_extra=varianza_del_ruido(pf))`, con una prueba que falla sin la corrección (`tests/test_modelo_hibrido.py`). Las variantes corregidas se llaman `hibc` y `hibc_inc`; los resultados de `hib` y `hib_inc` se conservan como están.

### Cómo predice la base lo que no ha visto (26 nov; `predecir.py`)

Dinámica reservada ×2, con vehículos generados aparte (ni examen ni conjunto de desarrollo). Raíz del error cuadrático medio al predecir el residuo de un paso:

| Pasos vistos | Residuo | Sin corrección | Corrección de hoy | Base aprendida |
|---|---|---|---|---|
| 20 | Desplazamiento | 6,7 mm | 1,4 mm | 1,4 mm |
| 20 | Giro | 0,0039 rad | 0,0027 rad | 0,0027 rad |
| 20 | Respuesta del volante | 0,011 rad | no la corrige | **0,0056 rad** |
| 80 | Desplazamiento | 5,4 mm | 0,19 mm | 0,19 mm |
| 80 | Giro | 0,0029 rad | 0,0023 rad | 0,0023 rad |
| 80 | Respuesta del volante | 0,026 rad | no la corrige | **0,016 rad** |

- **La parte nueva (el volante) se transfiere a efectos que no ha visto:** la mitad de error con 20 pasos y un 39 % menos con 80.
- **En desplazamiento y giro la red no añade nada** a las funciones a mano, ni aquí ni en la familia de entrenamiento (1,74 mm frente a 1,74 mm con 20 pasos vistos).
- **Sospecha sobre el entrenamiento:** la pérdida casi no bajó (de −18,5 a −19,5). La tolerancia de cada regresión no podía bajar de la del filtro (6 mm por paso) y los residuos son de 2–4 mm, así que ajustar mejor casi no se premiaba.

### Segunda tanda (fijada el 26 nov, antes de lanzar): corregir el fallo y reentrenar sin el suelo

| Variante | Qué cambia respecto a `hib` |
|---|---|
| `hibc` | La corrección del ruido de sensores. Misma base |
| `hibc_inc` | Lo mismo, con muestras de los coeficientes |
| `hib2` | Además, la base se reentrena sin el suelo de tolerancia (`--sigma-libre`). Al conducir se sigue usando la tolerancia del filtro |

Mismos datos, mismo conjunto de desarrollo y mismo criterio de la parte B. El examen sigue sin tocarse.

### Resultado de la segunda tanda y veredicto de la parte B (26 nov): ninguna variante cumple

Conjunto de desarrollo, 537 posibles de 600. Diferencia de maniobras completadas frente a la octava y, entre paréntesis, escenarios con choque:

| Condición | `octava` | `hibc` | `hib2` | `hibc_inc` | `techo` (parte A) |
|---|---|---|---|---|---|
| `base` | 93,1 % (0,3 %) | 0,0 (0,5 %) | 0,0 (0,5 %) | −5,6 (0,3 %) | +0,9 (0,0 %) |
| `reservada` (×1) | 91,4 % (1,2 %) | −0,6 (1,0 %) | −0,4 (0,8 %) | −5,4 (0,7 %) | +1,1 (0,2 %) |
| `reservada15` (×1,5) | 88,1 % (3,7 %) | 0,0 (**1,7 %**) | 0,0 (2,5 %) | −5,4 (1,3 %) | +3,0 (0,2 %) |
| `reservada2` (×2) | 83,1 % (4,8 %) | +1,1 (3,3 %) | +1,1 (3,3 %) | −3,7 (2,5 %) | +5,4 (0,7 %) |
| `ambas` (×1 y ruido) | 91,4 % (1,8 %) | **−2,4** (1,7 %) | −3,4 (2,3 %) | −10,1 (1,3 %) | +1,1 (0,8 %) |

- **`hibc`** (la base, con el fallo del ruido corregido): no completa más con ×1,5 ni ×2 (objetivo: 1,5 y 2,7 puntos). En choques cumple con ×1,5 (1,7 %; 0 escenarios nuevos y 12 menos, p = 0,0005) y no con ×2 (3,3 %; 6 / 15, p = 0,08). **Y estropea `ambas`:** pierde 2,4 puntos (7 / 20, p = 0,02). Corregir el fallo recuperó 5,6 de los 8 puntos perdidos, no todos.
- **`hib2`** (reentrenada sin el suelo de tolerancia): igual o peor. El suelo no era lo que limitaba: la tolerancia aprendida baja a 1 mm por paso, pero prediciendo la dinámica reservada rinde como la primera (volante: 0,0056 rad con 20 pasos vistos y 0,016 con 80).
- **`hibc_inc`** (con muestras de los coeficientes; `hib_inc` da lo mismo): es la que menos choca (1,3 % y 2,5 %, dentro del objetivo), pero pierde entre 4 y 10 puntos en todas las condiciones. La "media victoria" exigía no perder más de 1.
- **Veredicto: ninguna cumple. El examen no se toca** y la octava ronda sigue siendo el mejor modelo.
- **Lo que sí se ha visto:**
  - La base aprendida predice la respuesta del volante ante efectos que no ha visto con la mitad de error, y eso se traduce en menos choques con dinámica fuerte (de 22 escenarios a 10 con ×1,5), sin perder maniobras cuando no hay ruido de sensores.
  - No se traduce en más maniobras completadas. El techo ya decía que el modelo perfecto solo da 3 y 5,4 puntos; a la base le queda error justo donde más importa (0,016 rad con el volante en el tope).
  - Dar incertidumbre a la corrección reduce los choques, pero vuelve al planificador demasiado prudente, tanto con las distribuciones a priori fijadas a mano como con las aprendidas.
- **Lo que queda sin resolver:**
  - Por qué `hibc` pierde 2,4 puntos con ruido de sensores. Hipótesis sin comprobar: con ruido, las 24 funciones de más de la regresión de posición ajustan parte del ruido aunque la tolerancia sea la correcta.
  - No se ha separado cuánto de la mejora del volante viene de la red y cuánto de los 7 términos lineales que la acompañan.
  - La familia de entrenamiento no tiene ningún efecto de tipo "tope". Añadirlo acercaría el entrenamiento a lo que el examen reserva.

### La base aprendida (`hib`): cómo está hecha

- **`base.py`**: los cinco residuos de cada paso (respuesta de la velocidad y del volante; desplazamiento a lo largo, de lado y giro) como combinación lineal de las 7 funciones a mano más las que dan dos redes pequeñas (una para los actuadores y otra para el movimiento, 12 funciones cada una). Los coeficientes se ajustan mientras se conduce con la misma regresión bayesiana de hoy. Sin red es exactamente la corrección de hoy (`tests/test_modelo_hibrido.py`).
- **`familia.py`**: la familia de perturbaciones de entrenamiento, generadas al azar, y el generador de datos. No contiene los efectos reservados tal como están escritos en el examen.
- **`entrenar_base.py`**: entrena las redes sin etiquetas. Para cada vehículo perturbado, ajusta con los n primeros pasos y pide predecir los 40 siguientes con su incertidumbre. Aprende también la precisión a priori de sus coeficientes y la tolerancia de cada regresión.
- **En el planificador:** `base=<npz>` (experimento 10). Cada vehículo imaginado lleva sus coeficientes; con `res_muestras=1`, muestras en lugar de la media.

## Parte D · Incertidumbre de la posición (fijado el 26 nov 2026, antes de lanzar)

**De dónde sale.** Con errores de GPS que duran (parte C1 del experimento 14: un sesgo de 3 cm que dura unos 20 s, saltos de 10 cm y 0,1 s de retraso de la pose), la octava ronda choca en el 2,8 % de los escenarios de `eval_set_v2`, y en el 5,2 % si además hay dinámica desconocida.

**Diagnóstico** (con esos resultados, sin ejecutar nada):

- Choca tarde y cerca del objetivo: a los 20–22 s de mediana y a unos 2 m, al entrar en la calle de destino.
- Casi siempre contra una fila o el borde lateral (15 de 17, 27 de 31 y 45 de 47 según la condición).
- En calles estrechas: 2,2–2,5 m de media frente a 2,8 m.
- Son escenarios que sin errores de GPS se completaban pasando a 4–14 cm de las filas (lo normal son 30 cm).
- El planificador da su posición por exacta: un plan que pasa a 4 cm puntúa como seguro.

**Variantes** (la octava ronda con una opción más; lo declarado es siempre la magnitud nominal, como se hace con el ruido de los sensores):

| Variante | Opción | Qué hace |
|---|---|---|
| `pos` | `gps_pos=1` | Los vehículos imaginados (menos el primero) parten de posiciones desplazadas un error típico de 3 cm, por parejas opuestas y nuevas en cada decisión. Las políticas imaginadas ven la posición medida; los choques se comprueban con la desplazada |
| `ret` | `gps_ret=1` | Antes de imaginar, adelanta la pose medida los 0,1 s que llega tarde, con la velocidad y el volante medidos |
| `pos_ret` | las dos | |

**Elección con el conjunto de desarrollo** (`dev_set_v2`):

- **Condiciones:** `gps`, `gps_ambas` y `gps2` (el doble de error real con el mismo declarado). Y `sensores` con el error declarado pero ausente, solo para `pos`: mide lo que cuesta declarar un error que no existe. Con `ret` no se prueba: el retraso de un sistema se mide una vez.
- **"Choca menos":** con `gps` y `gps_ambas` juntas, menos escenarios con choque que la octava con p < 0,05 (McNemar exacto).
- **"No pierde maniobras":** en esas dos condiciones juntas, como mucho 1 punto menos de maniobras completadas.
- **"No estropea"** (variantes con `pos`): en `sensores`, como mucho 1 punto menos y no más choques con p < 0,05.
- **Pasa al examen** la variante que cumpla las tres. Si hay varias, la que más choques quite; a igualdad, la más sencilla.
- **Si ninguna cumple:** resultado negativo, sin tocar el examen.
- **Se informa también** de la línea de la parte C1 (chocar en menos del 2 % de los escenarios), que con 600 escenarios son 12 y por sí sola no decide.

**Confirmación en el examen** (`eval_set_v3`, 1 200 escenarios; no se ha usado con errores de GPS), una sola vez y solo la elegida, frente a la octava:

- **Cumple** si con `gps` y `gps_ambas` juntas choca en menos escenarios con p < 0,05 y no pierde más de 1 punto de maniobras, y en `sensores` no pierde más de 1 punto y el límite superior del 95 % de la diferencia de choques queda por debajo de 1 punto.
- **Si cumple,** pasa a ser el mejor modelo cuando hay un error de localización declarado.

### Resultado de la parte D (26 nov; `analizar_gps.py`): ninguna variante cumple

Conjunto de desarrollo, 537 posibles de 600. Maniobras completadas y, entre paréntesis, escenarios con choque:

| Condición | `octava` | `ret` | `pos` | `pos_ret` |
|---|---|---|---|---|
| `gps` | 89,2 % (3,8 %) | 89,4 % (3,8 %) | 89,6 % (3,7 %) | 89,6 % (3,0 %) |
| `gps_ambas` | 88,1 % (3,8 %) | 88,6 % (3,5 %) | 88,8 % (3,3 %) | 87,7 % (3,5 %) |
| `gps2` (error real ×2) | 82,5 % (8,5 %) | 80,4 % (9,8 %) | 84,0 % (8,2 %) | 83,1 % (8,8 %) |
| `sensores` (declarado y ausente) | 92,0 % (1,0 %) | – | 91,8 % (1,0 %) | – |

Con `gps` y `gps_ambas` juntas, escenarios en los que solo choca la variante / solo la octava: `ret` 13 / 15 (p = 0,85), `pos` 16 / 20 (p = 0,62), `pos_ret` 17 / 24 (p = 0,35).

- **"Choca menos": ninguna.** Las diferencias están dentro del azar.
- **No pierden maniobras ni estropean nada** cuando el error declarado no existe (`sensores`: −0,2 puntos y los mismos choques).
- **Veredicto: resultado negativo. El examen no se toca.**
- **Los choques cambian mucho de escenario** de una variante a otra (16 nuevos y 20 menos con `pos`) sin que cambie el total: con errores de GPS, chocar o no depende de detalles.

### Por qué no funciona (26 nov; `error_gps.py`, descriptivo)

El error de GPS de cada episodio sale de su semilla, así que se puede reconstruir paso a paso sin ejecutar nada. Octava ronda, conjunto de desarrollo, últimos 3 s de cada episodio:

| Condición | Choques | Episodios con un salto del GPS | Choques entre los que tienen salto | Choques entre los que no | Sesgo al final: choques / los demás |
|---|---|---|---|---|---|
| `gps` | 23 | 51 (8 %) | 2 de 51 (3,9 %) | 21 de 549 (3,8 %) | 5,2 / 3,7 cm |
| `gps_ambas` | 23 | 58 (10 %) | 2 de 58 (3,4 %) | 21 de 542 (3,9 %) | 5,1 / 3,6 cm |
| `gps2` | 51 | 51 (8 %) | 7 de 51 (13,7 %) | 44 de 549 (8,0 %) | 8,5 / 7,0 cm |

- **No son los saltos.** Era mi sospecha al ver el resultado, y los datos la descartan: con la magnitud normal se choca igual con salto que sin él. Con el doble de error los saltos pesan algo más, pero 44 de los 51 choques ocurren sin ninguno.
- **Es el sesgo lento, que es justo lo que se declaró:** se choca cuando es algo mayor de lo normal (5 cm frente a 3,7 cm de mediana).
- **Entonces, por qué no ayuda imaginar con ese error.** En una calle estrecha no existe un plan con más holgura: los vehículos imaginados desplazados solo sirven para elegir entre planes, y ahí no hay otro mejor. La variante ni se para más ni encuentra planes más anchos; por eso tampoco pierde maniobras.
- **Lo que haría falta** (sin probar): percibir las filas, que hoy el modelo no ve, o renunciar a las calles demasiado estrechas para el error de localización, cambiando choques por maniobras sin completar.

## Uso

```bash
# parte A (CESGA): octava y techo en 5 condiciones con el conjunto de desarrollo, unos 10 minutos cada una
sbatch --job-name=techo16 --array=0-9 --export=ALL,TAREAS=cluster/tareas/techo16_dev.txt cluster/lote.sbatch
uv run python experiments/16_modelo_hibrido/analizar_techo.py
uv run python experiments/16_modelo_hibrido/por_efecto.py              # que efectos explican el margen (no ejecuta nada)

# parte B, variante inc: 5 condiciones con el conjunto de desarrollo
sbatch --job-name=hib16 --array=0-4 --export=ALL,TAREAS=cluster/tareas/hib16_inc.txt cluster/lote.sbatch
uv run python experiments/16_modelo_hibrido/analizar_techo.py --modelo inc

# parte B, base aprendida: generar datos, entrenar y evaluar hib con el conjunto de desarrollo
J=$(sbatch --parsable --job-name=hib16_ent --array=0 --export=ALL,TAREAS=cluster/tareas/hib16_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=hib16_hib --array=0-4 --export=ALL,TAREAS=cluster/tareas/hib16_hib.txt cluster/lote.sbatch
uv run python experiments/16_modelo_hibrido/analizar_techo.py --modelo hib

# parte D: la octava y las tres variantes con errores de GPS, con el conjunto de desarrollo
sbatch --job-name=gps16 --array=0-13 --export=ALL,TAREAS=cluster/tareas/gps16_dev.txt cluster/lote.sbatch
uv run python experiments/16_modelo_hibrido/analizar_gps.py
```

Los resultados quedan en `runs/modelo16/<modelo>/<condición>/exam_dev_set_v2/`.
