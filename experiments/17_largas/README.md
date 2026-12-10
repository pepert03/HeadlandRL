# Experimento 17 · Políticas a propósito para las maniobras largas (vía 6)

**Pregunta:** ¿completa el planificador más maniobras largas si en su reserva hay políticas entrenadas solo con maniobras largas?

**De dónde sale.**

- Dos de cada tres fallos del mejor modelo son maniobras cuya referencia tiene 4 o 5 tramos: 55 de 85 en `eval_set_v3` con perturbaciones medias. En ellas completa el 59,6 %; en el resto, más del 90 %.
- En la biblioteca de entrenamiento (`joint_v1`) solo el 8 % de los escenarios son así (157 de 1 936). Las políticas apenas las practican.
- Lo que ha subido ese 60 % hasta ahora son mejores candidatas (experimento 15: 67 % con las políticas de la receta nueva), no un modelo interno mejor (experimento 16).

**Estado (27 nov 2026):** con el conjunto de desarrollo las políticas especialistas suben las maniobras largas del 61 % al 88 % sobre la reserva de hoy, y la reserva elegida (`lar_lote`) supera a la octava en 4,0 puntos. En el examen nuevo (`eval_set_v4`) completa entre 3,0 y 4,7 puntos más que la octava en las seis condiciones, pero no cumple "no choca más" en `ambas` (límite +1,25, margen 1): **no se adopta según lo fijado.** Los choques de más están en los escenarios imposibles.

## Qué se entrena

- **Biblioteca `largas_v1`:** 9 000 escenarios sorteados como los de `joint_v1` (con otra semilla, la 5), de los que se guardan solo los de referencia con 4 o 5 tramos (`scripts/build_scenario_library.py --min-segments 4`). Se esperan unos 700.
- **Políticas `E_pert_largas`** (10): cada una afina la `E_pert_gan_lote` de su misma semilla, practicando solo esa biblioteca. 20 millones de pasos con 32 simuladores, la receta del experimento 14 sin cambios y el currículo empezando en la maniobra completa (`configs/train_E_pert_largas.yaml`). El mejor modelo de cada una se elige con 140–200 escenarios largos apartados del entrenamiento.

## Variantes de la reserva

| Nombre | Reserva | Políticas | Se compara con |
|---|---|---|---|
| `lar_oct` | `octava` + las 10 `E_pert_largas` | 90 | `octava` |
| `lar_lote` | `nov_lote` + las 10 | 100 | `nov_lote` |
| `lar_peq` | `nov_peq` + las 10 | 31 | `nov_peq` |

Los ajustes del planificador son los de la octava ronda. `octava`, `nov_lote` y `nov_peq` ya están evaluadas con el conjunto de desarrollo (experimento 15).

## Elección con el conjunto de desarrollo (fijado el 26 nov 2026, antes de lanzar)

- **Conjunto:** `dev_set_v2` (537 posibles de 600), condiciones `base` y `ambas`.
- **Medida:** media de las maniobras posibles completadas en las dos condiciones (la del experimento 15).
- **"Las políticas largas ayudan"** (pregunta del experimento): juntando las tres parejas y las dos condiciones, en los escenarios de 4 o 5 tramos la reserva con `E_pert_largas` completa más que la misma reserva sin ellas, con p < 0,05 (McNemar exacto).
- **Regla de elección:** de las tres variantes, la de mayor medida; a menos de 0,5 puntos, la de menos políticas.
- **Pasa al examen** si supera a `octava` en al menos 1,5 puntos en la medida y no choca en más escenarios con p < 0,05 en ninguna de las dos condiciones.
- **Si no pasa:** resultado negativo, sin tocar ningún examen.
- **Se informa también** de las políticas solas (sin planificador) en `base`: `E_pert_largas` frente a `E_pert_gan_lote`, en total y en las maniobras de 4 o 5 tramos.

## Resultado con el conjunto de desarrollo (26–27 nov; `analizar.py`)

**Lo entrenado.** La biblioteca `largas_v1` tiene 684 escenarios (264 de 4 tramos y 420 de 5), de 9 000 sorteados. Las 10 políticas terminaron sus 20 millones de pasos (39–60 minutos cada una con 33 núcleos).

**Las políticas solas** (sin planificador, `base`, 10 repeticiones):

| Políticas | Completadas | En maniobras de 4 o 5 tramos |
|---|---|---|
| `E_pert_gan_lote` (de las que parten) | 70,3 ± 4,7 % | 39,0 ± 10,3 % |
| `E_pert_largas` | 66,4 ± 6,4 % | **65,6 ± 10,2 %** |

En las largas, +26,6 puntos (p < 0,0001). En el total, −3,9 (p = 0,14): pierden algo en las cortas, que ya no practican.

**En la reserva del planificador** (537 posibles de 600):

| Variante | Políticas | Condición | Completadas | Choques | Frente a la misma sin largas | 4 o 5 tramos: con / sin | Frente a `octava` |
|---|---|---|---|---|---|---|---|
| `lar_oct` | 90 | `base` | 96,8 % | 0,2 % | +3,7 | **88,1 % / 61,0 %** | +3,7 |
| `lar_oct` | 90 | `ambas` | 94,4 % | 1,7 % | +3,0 | 78,0 % / 62,7 % | +3,0 |
| `lar_lote` | 100 | `base` | 97,2 % | 0,2 % | +2,4 | 89,8 % / 78,0 % | +4,1 |
| `lar_lote` | 100 | `ambas` | 95,3 % | 1,8 % | +0,9 | 78,0 % / 72,9 % | +3,9 |
| `lar_peq` | 31 | `base` | 96,1 % | 0,2 % | +0,6 | 84,7 % / 79,7 % | +3,0 |
| `lar_peq` | 31 | `ambas` | 94,8 % | 1,5 % | +0,6 | 78,0 % / 74,6 % | +3,4 |

- **"Las políticas largas ayudan": sí.** En las maniobras de 4 o 5 tramos, juntando las tres parejas y las dos condiciones, la reserva con especialistas acierta sola en 48 escenarios y la misma sin ellas en 8 (p < 0,0001).
- **Donde más se nota es sobre la reserva de hoy:** del 61 % al 88 % en `base`, sin perder ni un escenario largo (16 / 0).
- **Medida** (media de `base` y `ambas`): `octava` 92,3 %; `lar_oct` 95,6 %; `lar_lote` **96,3 %**; `lar_peq` 95,4 %. Ninguna choca más que la octava.
- **Elegida: `lar_lote`** (la de mayor medida; las otras quedan a más de 0,5 puntos). **Pasa al examen:** +4,0 puntos sobre la octava (hacían falta 1,5).
- **Con 31 políticas** (`lar_peq`) queda a 0,9 puntos de la de 100.

## Confirmación en un examen nuevo (fijada el 26 nov 2026)

- **Examen:** `eval_set_v4`, generado como `eval_set_v3` con otra semilla (2030), 1 200 escenarios. `eval_set_v3` ya se usó para comparar reservas en el experimento 15.
- **Una sola vez y solo la elegida,** frente a `octava`, en `base` y `ambas` (secundarias: `nivel0`, `nivel1`, `sensores`, `reservada`).
- **"Completa más":** al menos 1,5 puntos más en `base` o en `ambas` con p < 0,05, sin perder más de 1 punto en la otra.
- **"No choca más":** en las dos, el límite superior del 95 % de la diferencia de escenarios con choque por debajo de 1 punto.
- **Si cumple las dos,** pasa a ser el mejor modelo (novena ronda).

## Resultado de la confirmación (27 nov; `analizar.py --confirmar lar_lote --examen eval_set_v4`)

`eval_set_v4`: 1 200 escenarios, 1 061 posibles, ninguno compartido con los conjuntos anteriores. `lar_lote` frente a la octava ronda, único uso de este examen:

| Condición | `octava` | `lar_lote` | Diferencia | Solo acierta `lar_lote` / solo `octava` (p) | Choques, `octava` → `lar_lote` | Solo choca `lar_lote` / solo `octava` | Límite del 95 % | 4 o 5 tramos |
|---|---|---|---|---|---|---|---|---|
| **`base`** | 93,0 % | **96,2 %** | **+3,2** | 36 / 2 (< 0,0001) | 0,1 → 0,2 % | 2 / 0 | +0,36 | 67,2 → 79,4 % |
| **`ambas`** | 89,3 % | **93,4 %** | **+4,1** | 57 / 13 (< 0,0001) | 2,2 → 2,7 % | 21 / 16 | **+1,25** | 51,1 → 71,8 % |
| `nivel0` | 95,3 % | 98,3 % | +3,0 | 35 / 3 (< 0,0001) | 0,4 → 0,2 % | 2 / 4 | +0,17 | 79,4 → 93,9 % |
| `nivel1` | 87,1 % | 90,7 % | +3,6 | 43 / 5 (< 0,0001) | 0,2 → 0,2 % | 1 / 1 | +0,19 | 44,3 → 61,1 % |
| `sensores` | 91,9 % | 95,1 % | +3,2 | 40 / 6 (< 0,0001) | 1,2 → 1,1 % | 9 / 11 | +0,45 | 62,6 → 74,8 % |
| `reservada` | 89,9 % | 94,6 % | +4,7 | 60 / 10 (< 0,0001) | 1,4 → 1,3 % | 12 / 13 | +0,60 | 52,7 → 72,5 % |

- **"Completa más": sí,** con mucho margen: entre 3,0 y 4,7 puntos en las seis condiciones.
- **"No choca más": no.** En `ambas` el límite superior del 95 % es +1,25 puntos y el margen era 1. No hay una diferencia de choques demostrada (21 / 16, p = 0,51), pero tampoco queda demostrado que no la haya.
- **Veredicto según lo fijado: no se adopta como mejor modelo.** La octava ronda lo sigue siendo.
- **Dónde están los choques de más: en los escenarios imposibles.** Juntando las seis condiciones (descriptivo):

  | Escenarios | Solo choca `lar_lote` / solo `octava` |
  |---|---|
  | Posibles (1 061) | 31 / 40 (p = 0,34) |
  | Imposibles (139) | 16 / 5 (p = 0,03) |

  En `ambas`: en los posibles choca en 22 frente a 25; en los imposibles, en 10 frente a 2. Donde la maniobra no se puede hacer, la octava se queda sin tiempo y `lar_lote` lo intenta y a veces choca.
- **Se queda parado mucho menos:** el 6,8 % del tiempo frente al 14,2 % (`ambas`), y deja sin terminar 146 episodios en lugar de 215.
- **La mejora no se encogió al pasar al examen** (en el conjunto de desarrollo, +4,1 y +3,9), al contrario que en el experimento 15.
- **Decide en lo mismo:** 278 ms frente a 273 (`base`) y 342 frente a 311 (`ambas`).
- **Como descripción:** juntando el conjunto de desarrollo y este examen en `ambas`, 27 / 22 (p = 0,57) y un límite de +0,92. No cuenta para el criterio, porque el conjunto de desarrollo se usó para elegir.

## Segunda parte · Que no intente lo imposible (fijado el 27 nov 2026, antes de lanzar)

**Diagnóstico** (`imposibles.py`, con los resultados que ya había):

- Los 10 choques de `lar_lote` en escenarios imposibles (`eval_set_v4`, `ambas`) ocurren pronto: 5 en el primer tramo, 3 en el tercero y solo 2 después del quinto. Limitar los tramos no los evitaría.
- En el conjunto de desarrollo ese exceso **no aparece**: 2 choques en imposibles frente a 3 de la octava. Con tan pocos casos no sirve para elegir un arreglo, y cabe que el exceso del examen sea azar.
- Hoy basta la media: un plan que acaba bien con 3 de los 5 vehículos imaginados puntúa más que quedarse parado, y se sigue.

**Conjunto para elegir:** `data/eval/dev_borde_v1.json`, 800 escenarios de la familia "al límite" (semilla 2031), de los que se espera que la mitad sean imposibles. No comparte escenarios con ningún examen.

**Variantes** (`lar_lote` con una opción más):

| Variante | Opción | Qué exige |
|---|---|---|
| `lar_q4p` | `quorum=4:quorum_parado=1` | Para arrancar (decidiendo parado), que el plan acabe bien con 4 de los 5 vehículos imaginados |
| `lar_q5p` | `quorum=5:quorum_parado=1` | Para arrancar, con los 5 |
| `lar_q4` | `quorum=4` | Siempre, con 4 de 5 |
| `lar_q5` | `quorum=5` | Siempre, con los 5 |

Un plan que no llega al quórum deja de contar como éxito y puntúa por debajo de quedarse parado.

**Reglas:**

- **¿Se reproduce el defecto?** En los escenarios imposibles de `dev_borde_v1` con `ambas`, `lar_lote` choca en más escenarios que la octava con p < 0,05 (McNemar exacto).
  - **Si no se reproduce:** no se elige ninguna variante. El exceso del examen no sería un defecto estable, y lo que tocaría es repetir la comparación de seguridad de `lar_lote` tal cual con más escenarios.
- **Si se reproduce,** una variante vale si:
  - **quita el defecto:** en esos escenarios choca en menos que `lar_lote` con p < 0,05 y no en más que la octava con p < 0,05;
  - **no cuesta maniobras:** en `dev_set_v2`, la media de `base` y `ambas` no baja más de 1 punto respecto a `lar_lote`.
- **Se elige** la de más maniobras en `dev_set_v2`; a menos de 0,5 puntos, la menos restrictiva (el orden de la tabla).
- **Confirmación:** otro examen nuevo, `eval_set_v5` (semilla 2032, 1 200 escenarios), una sola vez, la elegida frente a la octava y con el mismo criterio de antes ("completa más" y "no choca más").

### Resultado de la segunda parte (27 nov; `analizar_quorum.py`): el defecto se reproduce y ninguna variante lo arregla sin coste

`dev_borde_v1`: 800 escenarios al límite, 375 posibles y 425 imposibles, sin escenarios en común con ningún otro conjunto.

| Modelo | Imposibles con choque (`ambas`) | Posibles completados (`ambas` / `base`) | `dev_set_v2` (media) |
|---|---|---|---|
| `octava` | 4 (0,9 %) | 73,9 / 77,3 % | 92,3 % |
| `lar_lote` | **22 (5,2 %)** | 84,5 / 89,9 % | 96,3 % |
| `lar_q4p` (4 de 5, para arrancar) | 20 | 75,5 / 86,7 % | 94,4 % |
| `lar_q5p` (5 de 5, para arrancar) | 19 | 58,9 / 80,8 % | 91,3 % |
| `lar_q4` (4 de 5, siempre) | **10** | 59,5 / 77,6 % | 91,4 % |
| `lar_q5` (5 de 5, siempre) | 11 | 32,5 / 65,6 % | 85,5 % |

- **El defecto se reproduce:** en los imposibles con `ambas`, `lar_lote` choca en 22 y la octava en 4 (20 / 2, p = 0,0001). No era azar del examen.
- **Solo `lar_q4` lo quita** (5 / 17 frente a `lar_lote`, p = 0,017; no choca más que la octava, p = 0,15), **pero cuesta 4,8 puntos** en `dev_set_v2` (se admitía 1). Exigir el quórum solo para arrancar no quita los choques: ocurren ya en marcha.
- **Veredicto según lo fijado: resultado negativo.** Ninguna variante pasa al examen `eval_set_v5`, que no se ha generado.
- **Lo que significa:** con ruido y dinámica desconocida, las especialistas no distinguen bien una maniobra larga difícil de una imposible. Exigir más acuerdo entre los vehículos imaginados las frena en las dos por igual.

## Uso

```bash
# biblioteca, entrenamientos y evaluacion, encadenados (CESGA)
J1=$(sbatch --parsable --time=04:00:00 --export=ALL,MODE=joint,N=9000,SEMILLA=5,MIN_TRAMOS=4,NOMBRE=largas_v1 cluster/library.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --job-name=E_pert_largas --array=0-9 --cpus-per-task=33 --mem=24G \
     --export=ALL,COND=E_pert_largas,NO_EXAM=1,N_ENVS=32 cluster/train.sbatch)
sbatch --dependency=afterok:$J2 --job-name=largas17 --array=0-7 --export=ALL,TAREAS=cluster/tareas/largas17_dev.txt cluster/lote.sbatch
uv run python experiments/17_largas/analizar.py
```

Segunda parte (casos al límite y variantes del quórum):

```bash
J=$(sbatch --parsable --job-name=l17_bor --array=0 --export=ALL,TAREAS=cluster/tareas/largas17_borde_gen.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J --job-name=l17_q --array=0-19 --export=ALL,TAREAS=cluster/tareas/largas17_quorum.txt cluster/lote.sbatch
uv run python experiments/17_largas/imposibles.py          # diagnostico, no ejecuta nada
uv run python experiments/17_largas/analizar_quorum.py
```

Los resultados quedan en `runs/reserva17/`.
