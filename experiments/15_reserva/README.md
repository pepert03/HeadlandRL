# Experimento 15 · Políticas mejores en la reserva del planificador

**Pregunta:** ¿políticas sueltas mejores hacen mejor al planificador?

**De dónde sale.** El experimento 14 (parte A) dio una receta de entrenamiento con la que una política sola completa el 70,3 ± 4,4 % del examen, frente al 56,7 ± 14,2 % de la de siempre. El mejor modelo (la octava ronda del experimento 10) elige entre 80 políticas entrenadas con la receta antigua y completa el 93,5 % (`base`) y el 91,3 % (`ambas`). Las políticas nuevas llevan la misma red y las mismas entradas, así que caben en la reserva sin tocar el código.

**Estado (26 nov 2026):** hecho. En el conjunto de desarrollo gana la reserva pequeña (`nov_peq`, 21 políticas). En el examen completa más maniobras que la octava ronda (+2,8 puntos en `base`), pero con ruido de sensores y dinámica desconocida a la vez choca más (3,3 % frente a 1,2 %): **no cumple el criterio y no se adopta.** En la réplica con un examen nuevo de 1 200 escenarios el exceso de choques no se repite, pero ninguna de las dos candidatas cumple a la vez "completa más" y "no choca más": **la octava ronda sigue siendo el mejor modelo.** Las políticas nuevas dan al planificador entre 1 y 2 puntos, sobre todo en maniobras largas.

## Variantes

Solo cambia qué políticas hay en la reserva. Los ajustes del planificador son los de la octava ronda y no se tocan.

| Nombre | Reserva | Políticas |
|---|---|---|
| `octava` | La de hoy (referencia) | 80 |
| `nov_lote` | `octava` + las 10 de `E_pert_gan_lote` (receta nueva con 4 veces más datos; solas, 70,3 %) | 90 |
| `nov_gan` | `octava` + las 10 de `E_pert_gan` (receta nueva con los datos de siempre; solas, 60,5 %) | 90 |
| `nov_ambas` | `octava` + las 20 | 100 |
| `nov_peq` | La propia + las 10 de `E_pert_gan_lote` + las 10 de `E_pert_obl` (sin las 70 antiguas) | 21 |

- `nov_gan` es el control: añade 10 políticas que solas no son mejores que las antiguas. Si gana lo mismo que `nov_lote`, lo que cuenta es tener más políticas, no que sean mejores.
- `nov_peq` pregunta si bastan pocas políticas cuando son buenas.

## Elección con el conjunto de desarrollo (fijado el 26 nov 2026, antes de lanzar)

- **Conjunto:** `data/eval/dev_set_v2.json`, generado como el examen con otra semilla (600 escenarios, 537 posibles, ninguno compartido con el examen). Es su primer uso.
- **Condiciones:** `base` (perturbaciones medias) y `ambas` (además, ruido de sensores y dinámica desconocida).
- **Medida:** media de las maniobras posibles completadas en las dos condiciones.
- **Regla:** gana la variante de mayor medida. Si dos quedan a menos de 0,5 puntos, la de menos políticas.
- **Paso al examen:** solo si la ganadora cumple las tres cosas en el conjunto de desarrollo:
  - supera a `octava` en al menos **1,5 puntos** en la medida;
  - en ninguna de las dos condiciones choca en más de 0,5 puntos de escenarios por encima de `octava`;
  - decide en menos de 500 ms de media en las dos.
- **Si ninguna pasa:** resultado negativo. No se toca el examen.
- **Pregunta de `nov_peq`** (solo con el conjunto de desarrollo): "bastan 21 políticas" si queda a 1,5 puntos o menos de `octava` en la medida sin chocar más (mismo margen de 0,5 puntos).
- **Lo que distingue este tamaño:** 1,5 puntos son 8 escenarios de 537. Diferencias menores no se interpretan.

## Confirmación en el examen (fijada el 26 nov 2026)

- **Una sola vez y solo la ganadora,** en `eval_set_v2` (600 escenarios, 541 posibles), comparada escenario a escenario con la octava ronda ya examinada.
- **Condiciones del criterio:** `base` y `ambas`. Secundarias: `nivel0`, `nivel1`, `sensores` y `reservada`.
- **"Mejora al planificador":** en `base` o en `ambas` gana al menos **1,5 puntos** con p < 0,05 (McNemar exacto), en la otra no pierde más de 1 punto y en ninguna choca en más de 0,5 puntos de escenarios por encima de la octava.
- **Si se cumple:** pasa a ser el mejor modelo (novena ronda). Antes de darlo por bueno con parcelas oblicuas hay que repetir los exámenes de ±20° y ±30°.
- **Si no se cumple:** no se adopta y se informa tal cual.
- **Se informa también:** por tramos de la maniobra de referencia, tiempo por decisión y choques.
- **No se elige nada con el examen.**

## Resultado con el conjunto de desarrollo (26 nov; `analizar.py`)

Maniobras posibles completadas (537 posibles de 600):

| Variante | Políticas | `base` | `ambas` | Medida | Frente a `octava` | Choques (`base` / `ambas`) | ms por decisión (`base` / `ambas`) |
|---|---|---|---|---|---|---|---|
| `octava` | 80 | 93,1 % | 91,4 % | 92,3 % | – | 0,3 / 1,8 % | 251 / 287 |
| `nov_lote` | 90 | 94,8 % | 94,4 % | 94,6 % | +2,3 | 0,2 / 1,2 % | 274 / 337 |
| `nov_gan` (control) | 90 | 93,1 % | 92,2 % | 92,6 % | +0,4 | 0,3 / 1,0 % | 283 / 295 |
| `nov_ambas` | 100 | 95,0 % | 94,4 % | 94,7 % | +2,4 | 0,2 / 1,8 % | 287 / 331 |
| **`nov_peq`** | **21** | 95,5 % | 94,2 % | **94,9 %** | **+2,6** | 0,2 / 1,2 % | 214 / 224 |

- **Gana `nov_peq`.** Las tres variantes con las políticas de `E_pert_gan_lote` quedan a menos de 0,5 puntos entre sí, y la regla elige la de menos políticas. Escenario a escenario frente a `octava`: 17 / 4 en `base` (p = 0,007) y 19 / 4 en `ambas` (p = 0,003).
- **Pasa al examen:** +2,6 puntos (hacían falta 1,5), no choca más y decide en 214–224 ms.
- **Cuenta que sean mejores, no que haya más:** el control `nov_gan` (10 políticas más, pero no mejores) se queda en +0,4.
- **"¿Bastan 21 políticas?": sí,** en el conjunto de desarrollo.
- **Dónde gana: en las maniobras largas.** Con 4 o 5 tramos de referencia (59 escenarios), `base`: `octava` 61,0 %, `nov_gan` 61,0 %, `nov_lote` 78,0 %, `nov_peq` 79,7 %. En `ambas`: 62,7 / 64,4 / 72,9 / 74,6 %.
- **Conduce más brusco:** 2,64 °/paso de volante frente a 1,38 (`base`).

## Resultado de la confirmación en el examen (26 nov; `analizar.py --examen eval_set_v2 --ganadora nov_peq`)

`nov_peq` frente a la octava ronda, en `eval_set_v2` (541 posibles de 600). Único uso del examen en este experimento:

| Condición | `octava` (80) | `nov_peq` (21) | Diferencia | Solo acierta `nov_peq` / solo `octava` (p) | Choques, `octava` → `nov_peq` | ms por decisión |
|---|---|---|---|---|---|---|
| **`base`** | 93,5 % | **96,3 %** | **+2,8** | 17 / 2 (0,0007) | 0,2 → 0,0 % | 244 → 183 |
| **`ambas`** | 91,3 % | 92,2 % | +0,9 | 18 / 13 (0,47) | **1,2 → 3,3 %** | 290 → 215 |
| `nivel0` | 96,9 % | 98,5 % | +1,7 | 12 / 3 (0,035) | 0,0 → 0,3 % | 211 → 179 |
| `nivel1` | 89,6 % | 89,8 % | +0,2 | 13 / 12 (1) | 0,0 → 0,2 % | 293 → 199 |
| `sensores` | 92,4 % | 94,8 % | +2,4 | 16 / 3 (0,004) | 1,0 → 0,8 % | 274 → 212 |
| `reservada` | 91,5 % | 94,8 % | +3,3 | 25 / 7 (0,002) | 1,5 → 1,3 % | 300 → 198 |

- **"Mejora al planificador": no.** Gana lo exigido en `base` (+2,8, p = 0,0007) y no pierde en `ambas`, pero en `ambas` choca en 2,2 puntos más de escenarios (20 frente a 7); el margen era 0,5. **No se adopta: la octava ronda sigue siendo el mejor modelo.**
- **El exceso de choques es real en el examen:** 17 escenarios donde solo choca `nov_peq` y 4 donde solo choca la octava (p = 0,007).
- **Solo aparece con el ruido de sensores y la dinámica desconocida a la vez.** Con cada cosa por separado choca igual que la octava (5 frente a 6 y 8 frente a 9 escenarios).
- **Cómo son esos 20 choques:** 12 contra una fila y 8 por salirse del recinto; 6 son escenarios imposibles; calles más estrechas que la media (2,32 m frente a 2,79). En esos mismos escenarios la octava se queda sin tiempo en 9, acierta en 8 y choca en 3.
- **Es menos prudente:** pasa parado el 7,9 % del episodio (la octava, el 12,1 %) y se queda sin tiempo en 73 escenarios (92). Parte de lo que la octava dejaba sin terminar lo termina, y parte lo estrella.
- **El conjunto de desarrollo no lo anticipó:** allí `nov_peq` chocó menos que la octava en `ambas` (7 frente a 11). Juntando los dos conjuntos (1 200 escenarios): 27 frente a 18 choques (20 / 11, p = 0,15).
- **Un defecto del criterio, visto después:** el margen de 0,5 puntos son 3 escenarios, menos de lo que cambia la propia octava entre un conjunto y otro (11 y 7). Con 600 escenarios no se distingue una diferencia tan pequeña. El veredicto se mantiene tal como estaba fijado.
- **Lo que sí queda establecido** (examen): con 21 políticas en lugar de 80 completa más maniobras en 4 de las 6 condiciones (p < 0,05) y decide un 15–35 % más rápido (179–215 ms). Por tramos, en `base`: 1 tramo, 99,7 % frente a 98,3 %; 3 tramos, 97,0 % frente a 92,8 %; 4 o 5 tramos, 79,0 % frente a 72,6 %.
- **Qué no se hace:** examinar ahora `nov_lote` o `nov_ambas` sería elegir con el examen. Cualquier variante nueva (o repetir esta comparación) necesita un examen nuevo.

## Réplica en un examen nuevo (fijada el 26 nov 2026, antes de generarlo)

**Por qué.** En `eval_set_v2` `nov_peq` completa más pero choca más en `ambas`; en el conjunto de desarrollo chocó menos. Con 600 escenarios y 7–20 choques no se distingue. `eval_set_v2` ya se ha usado para esta pregunta, así que hace falta un examen nuevo y mayor.

- **Examen:** `data/eval/eval_set_v3.json`, generado como `eval_set_v2` con otra semilla (2029) y el doble de escenarios: 1 200 (240 por familia, 200 al límite y 40 nominales). Se comprueba que ninguno coincide con los de `eval_set_v2` ni con los del conjunto de desarrollo.
- **Modelos:** `octava` (referencia), `nov_peq` (la elegida con el conjunto de desarrollo) y `nov_lote` (segunda candidata).
  - `nov_lote` conserva las 70 políticas antiguas, por si son las que dan la prudencia. En el conjunto de desarrollo rindió como `nov_ambas` con menos políticas. No se ha examinado nunca.
- **Condiciones del criterio:** `base` y `ambas`. Secundarias: `nivel0`, `nivel1`, `sensores` y `reservada`.
- **Para cada candidata, frente a `octava` y escenario a escenario:**
  - **"Completa más":** en `base` o en `ambas` gana al menos 1,5 puntos con p < 0,025 (McNemar exacto; el 0,05 se reparte entre las dos candidatas), y en la otra no pierde más de 1 punto.
  - **"No choca más":** en `base` y en `ambas`, el límite superior del intervalo de confianza unilateral del 95 % de la diferencia de escenarios con choque (candidata menos octava, emparejada, sobre los 1 200) queda por debajo de **1 punto**.
  - **"Choca más":** en `base` o en `ambas` choca en más escenarios con p < 0,05 (McNemar exacto sobre los choques).
- **Veredicto:** se adopta como mejor modelo (novena ronda) la candidata que cumpla "completa más" y "no choca más". Si cumplen las dos, `nov_peq`, por tener menos políticas. Si una completa más pero no llega a "no choca más" ni a "choca más", la seguridad queda sin decidir y no se adopta.
- **El intervalo:** con x escenarios en los que solo choca la candidata, y en los que solo choca la octava y N = 1 200, la diferencia es (x − y) / N y su error típico √(x + y − (x − y)² / N) / N; el límite es la diferencia más 1,645 errores típicos.
- **Qué distingue este tamaño:** si las dos chocan igual (unos 15 escenarios discordantes por cada lado), el límite queda en torno a +0,75 puntos y pasa. Un exceso como el de `eval_set_v2` (2,2 puntos) no pasaría.
- **El resultado de `eval_set_v2` se mantiene** como está escrito arriba. Esta réplica decide si se adopta algo.
- **No se elige nada con este examen.**
- **Generado (26 nov, trabajo 12060057 del CESGA):** 1 200 escenarios, 1 073 posibles (599 de 1 tramo, 16 de 2, 322 de 3, 51 de 4 y 85 de 5), 629 en espejo. Ninguno repetido ni compartido con `eval_set_v2` ni con el conjunto de desarrollo.

## Resultado de la réplica (26 nov; `analizar.py --replica`)

`eval_set_v3`, 1 073 posibles de 1 200. Maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Condición | `octava` (80) | `nov_peq` (21) | Frente a `octava` (p) | `nov_lote` (90) | Frente a `octava` (p) |
|---|---|---|---|---|---|
| **`base`** | 92,1 % (0,2 %) | 93,3 % (0,2 %) | +1,2 (0,041) | 93,7 % (0,2 %) | **+1,6 (0,008)** |
| **`ambas`** | 89,0 % (1,6 %) | 90,1 % (1,7 %) | +1,1 (0,14) | 90,8 % (1,9 %) | **+1,8 (0,011)** |
| `nivel0` | 94,6 % (0,5 %) | 96,6 % (0,1 %) | +2,0 (0,0003) | 96,6 % (0,2 %) | +2,0 (< 0,0001) |
| `nivel1` | 85,7 % (0,2 %) | 86,4 % (0,2 %) | +0,7 (0,40) | 87,7 % (0,2 %) | +2,0 (0,003) |
| `sensores` | 91,6 % (0,3 %) | 92,5 % (0,4 %) | +0,9 (0,11) | 93,3 % (0,4 %) | +1,7 (0,002) |
| `reservada` | 89,5 % (1,0 %) | 91,3 % (1,2 %) | +1,9 (0,006) | 91,4 % (1,2 %) | +2,0 (0,003) |

Choques escenario a escenario en las condiciones del criterio (solo choca la candidata / solo la octava; límite superior del 95 % de la diferencia):

| Candidata | `base` | `ambas` |
|---|---|---|
| `nov_peq` | 1 / 1; +0,19 puntos | 15 / 14; +0,82 puntos |
| `nov_lote` | 2 / 1; +0,32 puntos | 15 / 11; **+1,03 puntos** |

- **`nov_peq`: "completa más", no; "no choca más", sí.** Gana 1,2 y 1,1 puntos; hacían falta 1,5 con p < 0,025.
- **`nov_lote`: "completa más", sí; "no choca más", no.** Gana 1,6 y 1,8 puntos (p = 0,008 y 0,011), pero el límite de los choques en `ambas` es +1,03 puntos y el margen era 1. Se queda fuera por 0,03 puntos. "Choca más": tampoco (p = 0,56).
- **Veredicto: no se adopta ninguna.** La octava ronda sigue siendo el mejor modelo.
- **El exceso de choques de `nov_peq` en `eval_set_v2` no se repite:** aquí choca en 20 escenarios de 1 200 en `ambas`, y la octava en 19.
- **La mejora al completar es constante y pequeña:** las dos candidatas ganan en las 6 condiciones, entre 0,7 y 2,0 puntos. En `eval_set_v2` y en el conjunto de desarrollo `nov_peq` había ganado 2,4–2,8.
- **Sigue estando en las maniobras largas** (4 o 5 tramos, 136 escenarios): en `base`, 66,9 % (`nov_peq`) y 67,6 % (`nov_lote`) frente a 59,6 %; en `ambas`, 55,1 % y 57,4 % frente a 49,3 %.
- **21 políticas rinden como 80,** y deciden en 181–229 ms en lugar de 249–337. `nov_lote` tarda lo mismo que la octava.
- **`nov_peq` mueve el volante más bruscamente** (2,39 °/paso frente a 1,33 en `base`); `nov_lote`, poco más que la octava (1,60).
- **Todo junto, solo como descripción** (no entra en el criterio):
  - `nov_peq`, 2 400 escenarios (desarrollo, `v2` y `v3`): `base` 94,6 % frente a 92,7 % (58 / 17); `ambas` 91,7 % frente a 90,2 % (71 / 39); choques en `ambas`, 47 frente a 37 (35 / 25, p = 0,25).
  - `nov_lote`, 1 800 escenarios (desarrollo y `v3`): `base` 94,0 % frente a 92,4 %; `ambas` 92,0 % frente a 89,8 %; choques en `ambas`, 30 frente a 30.
- **El examen nuevo es algo más duro para la octava:** 94,6 / 92,1 / 85,7 % (`nivel0` / `base` / `nivel1`) y 89,0 % en `ambas`, frente a 96,9 / 93,5 / 89,6 % y 91,3 % en `eval_set_v2`. Tiene más maniobras de 4 o 5 tramos (12,7 % de las posibles frente a 11,5 %) y en ellas la octava completa el 59,6 % (72,6 % en `eval_set_v2`).

## Uso

```bash
# conjunto de desarrollo (CESGA): 5 variantes x 2 condiciones, unos 10 minutos cada una con 32 nucleos
sbatch --job-name=res15_dev --array=0-9 --export=ALL,TAREAS=cluster/tareas/reserva15_dev.txt cluster/lote.sbatch
uv run python experiments/15_reserva/analizar.py                      # tabla y regla de eleccion

# confirmacion de la ganadora en el examen
sbatch --job-name=res15_ex --array=0-5 --export=ALL,TAREAS=cluster/tareas/reserva15_examen.txt cluster/lote.sbatch
uv run python experiments/15_reserva/analizar.py --examen eval_set_v2 --ganadora <nombre>

# replica en un examen nuevo: generarlo y evaluar octava, nov_peq y nov_lote en 6 condiciones
J=$(sbatch --parsable --job-name=res15_gen --array=0 --export=ALL,TAREAS=cluster/tareas/reserva15_v3_gen.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=res15_v3 --array=0-17 --export=ALL,TAREAS=cluster/tareas/reserva15_v3.txt cluster/lote.sbatch
uv run python experiments/15_reserva/analizar.py --replica            # criterio de la replica
```

Los resultados quedan en `runs/reserva15/<variante>/<condición>/exam_<conjunto>/`.
