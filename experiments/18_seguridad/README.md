# Experimento 18 · El modelo aprendido como seguridad ante una dinámica más fuerte

**Pregunta:** ¿choca menos el planificador cuando la dinámica es más fuerte de lo previsto si imagina con una corrección aprendida de la respuesta del volante y de la velocidad, sin perder maniobras en ninguna condición?

**De dónde sale.** Es la segunda de las tres vías pedidas el 28 de noviembre. En el experimento 16 la corrección con base aprendida (`hibc`) no cumplió el criterio de entonces, que pedía completar más maniobras. Lo que sí hizo fue bajar los choques con dinámica desconocida ×1,5 del 3,7 % al 1,7 % (p = 0,0005). Quedaron dos problemas:

- Perdía 2,4 puntos con ruido de sensores. Sospecha sin comprobar: las 24 funciones que la red añade a la corrección de la posición ajustan parte del ruido. En desplazamiento y giro la red no mejoraba nada a las funciones a mano.
- La familia de entrenamiento no tenía ningún efecto de tipo "tope", y lo que más maniobras cuesta con la dinámica reservada es el tope de giro más corto a un lado.

**Aviso sobre el criterio.** El objetivo de seguridad se plantea después de haber visto el resultado de `hibc` con el conjunto de desarrollo. Por eso las variantes de aquí son nuevas, se eligen otra vez con el conjunto de desarrollo y se confirman una sola vez en un examen que no se ha usado para esta pregunta.

## Variantes

Cada una es la octava ronda con la corrección de base aprendida solo en los actuadores (`base_cin=0`): la respuesta de la velocidad y del volante se corrige con la red; el desplazamiento y el giro, con las funciones a mano de hoy, exactamente (prueba `test_base_solo_actuadores_deja_el_movimiento_como_hoy`).

| Variante | Base | Qué ha visto al entrenar |
|---|---|---|
| `hiba` | `runs/modelo16/base.npz` (la del experimento 16, sin reentrenar) | La familia de siempre: ningún efecto de tipo tope |
| `hibt` | `runs/modelo18/base_t.npz` (reentrenada) | La familia con topes (`FamiliaTopes`): tope de giro de cada lado hasta un 30 % más corto, volante con velocidad limitada (12–60 °/s) y velocidad máxima hasta un 20 % menor |

**Lo que cambia en lo que se puede afirmar.** Dos de los efectos nuevos de `hibt` son del mismo tipo que dos de la dinámica reservada del examen (tope más corto a un lado y volante con velocidad limitada), con otros rangos. Con `hibt`, la parte del volante de la dinámica reservada deja de ser "algo que no ha visto". `hiba` sí la mide como no vista.

## Elección con el conjunto de desarrollo (fijado el 28 nov 2026, antes de lanzar)

- **Conjunto:** `dev_set_v2` (537 posibles de 600), condiciones `base`, `reservada`, `reservada15`, `reservada2` y `ambas`. La octava ya está evaluada en las cinco (experimento 16).
- **"Recupera la seguridad":** juntando `reservada15` y `reservada2`, choca en menos escenarios que la octava con p < 0,05 (McNemar exacto).
- **"No pierde maniobras":** en ninguna de las cinco condiciones completa más de 1 punto menos que la octava.
- **"No estropea lo normal":** en `base`, `reservada` y `ambas` no choca en más escenarios con p < 0,05.
- **Pasa al examen** la variante que cumpla las tres. Si cumplen las dos, la que más choques quite; a igualdad, `hiba` (no ha visto los topes y no necesita reentrenar).
- **Si ninguna cumple:** resultado negativo, sin tocar el examen.
- **Se informa también** de si `hiba` recupera los 2,4 puntos que `hibc` perdía en `ambas`: comprueba la sospecha sobre las funciones de la posición.

## Confirmación en el examen (fijada el 28 nov 2026)

- **Examen:** `eval_set_v3` (1 200 escenarios). No se ha usado con dinámica ×1,5 ni ×2, ni para ninguna variante del modelo híbrido.
- **Una sola vez y solo la elegida,** frente a la octava, en las cinco condiciones.
- **Cumple** si, juntando `reservada15` y `reservada2`, choca en menos escenarios con p < 0,05; en ninguna condición pierde más de 1 punto; y en `base`, `reservada` y `ambas` el límite superior del 95 % de la diferencia de escenarios con choque queda por debajo de 1 punto.
- **Si cumple,** pasa a ser el mejor modelo (novena ronda): no pierde en lo normal y es más seguro cuando la dinámica se aparta de lo previsto.

## Resultado con el conjunto de desarrollo (28 nov 2026; `analizar.py`): ninguna variante cumple

**Lo entrenado.** La base con topes (`base_t.npz`) se entrenó con 18 494 vehículos perturbados (4 millones de pasos) en 8 minutos. En vehículos apartados predice la respuesta del volante con un tercio del error de no corregir (0,0084 rad frente a 0,022 con 80 pasos vistos).

`dev_set_v2`, 537 posibles de 600. Diferencia de maniobras completadas frente a la octava y, entre paréntesis, escenarios con choque:

| Condición | `octava` | `hiba` | `hibt` | `hibc` (experimento 16) |
|---|---|---|---|---|
| `base` | 93,1 % (0,3 %) | 0,0 (0,5 %) | +0,2 (0,5 %) | 0,0 (0,5 %) |
| `reservada` (×1) | 91,4 % (1,2 %) | −0,7 (1,2 %) | −0,2 (0,8 %) | −0,6 (1,0 %) |
| `reservada15` (×1,5) | 88,1 % (3,7 %) | +0,2 (**1,7 %**) | −0,7 (2,7 %) | 0,0 (1,7 %) |
| `reservada2` (×2) | 83,1 % (4,8 %) | +0,9 (3,3 %) | +0,9 (3,5 %) | +1,1 (3,3 %) |
| `ambas` (×1 y ruido) | 91,4 % (1,8 %) | **−2,8** (1,8 %) | **−3,5** (3,5 %) | −2,4 (1,7 %) |

Con ×1,5 y ×2 juntas, escenarios en los que solo choca la variante / solo la octava: `hiba` 5 / 26 (p = 0,0002), `hibt` 7 / 21 (p = 0,013).

- **"Recupera la seguridad": sí, las dos.** Con dinámica más fuerte chocan en menos escenarios que la octava.
- **"No pierde maniobras": no.** Con ruido de sensores `hiba` pierde 2,8 puntos (p = 0,008) y `hibt` 3,5 (p = 0,0002); se admitía 1.
- **"No estropea lo normal":** `hiba` sí; `hibt` no (en `ambas` choca en 15 escenarios nuevos frente a 5 menos, p = 0,04).
- **Veredicto según lo fijado: resultado negativo. El examen no se toca** y la octava ronda sigue siendo el mejor modelo.
- **La sospecha era falsa.** Quitar las funciones de la red de la corrección de la posición no recupera nada con ruido de sensores (−2,8 frente a −2,4). Lo que estropea es la propia corrección de los actuadores: se ajusta con la velocidad y el volante medidos, que llevan ruido, y lo que predice con ellos empeora lo imaginado.
- **Entrenar con topes no ayuda:** `hibt` no completa más que `hiba` con dinámica fuerte y es peor con ruido.
- **Lo que queda en pie:** sin ruido de sensores, la corrección aprendida de los actuadores reduce los choques con dinámica fuerte a menos de la mitad (22 → 10 con ×1,5) sin perder maniobras. Para usarla haría falta que la regresión tuviera en cuenta el ruido de sus propias entradas, o apagarla cuando se declara ruido.

## Uso

```bash
# CESGA: datos con topes y base reentrenada; después, las dos variantes con el conjunto de desarrollo
J=$(sbatch --parsable --job-name=s18_ent --array=0 --export=ALL,TAREAS=cluster/tareas/seg18_entrenar.txt cluster/lote.sbatch)
sbatch --job-name=s18_a --array=0-4 --export=ALL,TAREAS=cluster/tareas/seg18_hiba.txt cluster/lote.sbatch
sbatch --dependency=afterok:$J --job-name=s18_t --array=0-4 --export=ALL,TAREAS=cluster/tareas/seg18_hibt.txt cluster/lote.sbatch
uv run python experiments/18_seguridad/analizar.py
```

Los resultados quedan en `runs/modelo18/<variante>/<condición>/exam_dev_set_v2/`.
