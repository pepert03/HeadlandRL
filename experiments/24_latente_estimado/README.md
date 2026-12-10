# Experimento 24 · El modelo latente sin los datos reales del vehículo

**Pregunta:** el modelo latente del experimento 23 recibe los 4 parámetros reales del vehículo (distancia entre ejes, giro máximo y los dos retardos). Si en su lugar recibe los que estima mientras conduce el filtro de partículas de la octava ronda, ¿cuánto pierde, y sigue por delante de la octava ronda?

**De dónde sale.** El experimento 23 superó a la octava ronda en MuJoCo, pero con una ventaja que el vehículo real no tendrá: conocer sus parámetros exactos. Prueba pedida el 2 de diciembre de 2026.

## Qué se mide (fijado el 2 dic 2026, antes de lanzar)

**No se entrena nada.** Los mismos tres modelos del experimento 23 (`runs/latente23`, su política sola, que era lo mejor), cambiando solo de dónde salen 4 de sus 19 números de entrada (`latente.py`, opción `mu=`):

| Nombre | De dónde salen los 4 parámetros del vehículo |
|---|---|
| `lat4_pi` | los reales (ya medido en el experimento 23) |
| `lat4f_pi` | la media del filtro de partículas de la octava ronda (`experiments/10_rollout/identificador.py`), tal cual: 512 partículas, observa cada paso y se renueva en cada decision. Antes de moverse vale el centro del rango |
| `lat4c_pi` | siempre el centro del rango de entrenamiento: no sabe nada del vehículo |

- Los 3 parámetros del viñedo siguen siendo los reales: en el vehículo salen del mapa, y la octava ronda también los tiene.
- El filtro va con sus ajustes de la octava ronda, sin tocar. No se ajusta nada con el resultado delante y no hay segunda tanda.
- **El error de la estimación queda registrado** en cada escenario (`episodes.csv`): `err_filtro` (media de los 4 parámetros al final), `err_filtro_medio` (media a lo largo del episodio) y uno por parámetro (`err_L`, `err_delta_max`, `err_tau_v`, `err_tau_delta`), en unidades del rango de entrenamiento (0 = exacto, 1 = todo el rango). Como en la octava ronda, la distancia entre ejes se compara con la efectiva.

## Con qué se compara

`dev_set_v2`, `mj1` y `mj2` juntas, McNemar exacto escenario a escenario. El modelo es el de la **semilla 0**, el fijado en el experimento 23; las semillas 1 y 2 se dan como descripción. Criterio de siempre: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso.

- **P1 · ¿Cuánto cuesta no conocer el vehículo?** `lat4f_pi` frente a `lat4_pi` (89,1 %).
- **P2 · ¿Sigue por delante del modelo a mano?** `lat4f_pi` frente a `octava` (81,2 %), que es la que decide, y frente a `oct_sin` (87,0 %). Aquí ninguno recibe el vehículo real.
- **P3 · ¿Sirve estimar, o da igual no saber nada?** `lat4f_pi` frente a `lat4c_pi`.
- **Error de la estimación:** se describe por parámetro y por tipo de escenario, junto al que comete el mismo filtro dentro de la octava ronda en los mismos escenarios. Sin regla de decisión.
- **Si en P2 "supera" a `octava`,** se confirma una sola vez en un examen nuevo (`eval_set_v6`, 1 200 escenarios, que se genera entonces), porque `eval_set_v3` ya se usó con MuJoCo en el experimento 23.

**Cautelas escritas antes de ver nada:**

- En MuJoCo el vehículo tiene cuatro ruedas, agarre finito y pendiente. El filtro lo ajusta a un modelo más simple, así que parte de lo que estima compensa efectos que ese modelo no tiene, y el "error" frente al parámetro nominal no es limpio. En el experimento 20 la corrección aprendida ya restaba puntos en esta física.
- El modelo latente nunca se entrenó con parámetros equivocados. Si pierde mucho, no dirá que estimar no sirva, sino que este modelo no tolera el error; el arreglo sería entrenarlo con la estimación, que es otro experimento.
- Sigue sin ser una comparación entre iguales del todo: el modelo latente se entrenó en MuJoCo y la octava ronda no.
- Antes de escribir estas reglas se hizo una prueba de funcionamiento con 10 escenarios del conjunto de desarrollo (completó 6 con el filtro, 8 con los reales y 5 con el centro). No se cambió nada a raíz de ella.

## Resultado (2 dic 2026)

**En una línea:** sin los datos reales del vehículo el modelo latente pierde 15 puntos y vuelve a quedar por debajo de la octava ronda. Estimar sirve (12 puntos mejor que no saber nada), pero este modelo tolera mal el error de la estimación.

`dev_set_v2`, `mj1` y `mj2` juntas, maniobras posibles completadas y, entre paréntesis, escenarios con choque:

| Parámetros del vehículo | Semilla 0 (la fijada) | Semilla 1 | Semilla 2 |
|---|---|---|---|
| Reales (`lat4_pi`) | 89,1 % (6,2 %) | 86,1 % (8,2 %) | 89,1 % (10,3 %) |
| Estimados por el filtro (`lat4f_pi`) | 74,3 % (18,2 %) | 70,6 % (24,8 %) | 78,0 % (21,9 %) |
| El centro del rango (`lat4c_pi`) | 62,2 % (20,9 %) | 60,0 % (28,3 %) | 61,5 % (26,8 %) |
| `octava` / `oct_sin` | 81,2 % (8,6 %) / 87,0 % (7,9 %) | | |

- **P1 · ¿Cuánto cuesta no conocer el vehículo? No llega, y choca más.** −14,8 puntos (19 escenarios a favor, 178 en contra, p < 0,0001); choques del 6,2 % al 18,2 %.
- **P2 · ¿Sigue por delante del modelo a mano? No llega, y choca más.** Frente a `octava`, −6,9 puntos (82 / 156, p < 0,0001) y choques 18,2 % frente a 8,6 %. Frente a `oct_sin`, −12,7 puntos. Con las otras semillas, −10,6 y −3,2 frente a `octava`: en ninguna la alcanza. No hay confirmación ni examen nuevo.
- **P3 · ¿Sirve estimar? Sí: supera.** +12,1 puntos frente al centro del rango (187 / 57, p < 0,0001) y algo menos de choques (p = 0,037). No saber nada cuesta 26,9 puntos.

**El error de la estimación** (mediana por escenario, `mj1` y `mj2`; 0 = exacto, 1 = todo el rango de entrenamiento):

| | Media de los 4 | Distancia entre ejes | Giro máximo | Retardo de velocidad | Retardo de volante |
|---|---|---|---|---|---|
| Al final de la maniobra | 0,099 | 0,208 | 0,027 | 0,027 | 0,061 |

- A lo largo de la maniobra el error medio es 0,119: al principio el filtro no sabe nada.
- **El error está casi todo en la distancia entre ejes** (una quinta parte del rango). El giro máximo y los retardos salen bien.
- El mismo filtro dentro de la octava ronda comete el mismo error en estos escenarios (0,097): la estimación es igual de buena o mala; lo que cambia es cuánto le afecta a cada uno.
- **El error explica la pérdida.** Ordenando los escenarios por error: en el tercio con menos error (menos de 0,07) completa el 92,5 % (93,9 % con los reales); en el tercio medio, 76,8 % (90,8 %); en el tercio con más error (más de 0,12), 53,6 % (82,7 %).

**Por tipo de escenario** (reales / filtro / centro / `octava`): `id` 89,6 / 73,8 / 62,9 / 80,0 %; `ood_geometry` 97,9 / 88,7 / 84,5 / 93,7 %; `ood_dynamics` 75,9 / 65,6 / 54,0 / 70,1 %; `ood_joint` 92,4 / 89,8 / 64,4 / 89,0 %; `feasibility_edge` 84,4 / 27,1 / 5,2 / 61,5 %. Donde más se hunde es en los escenarios al límite de lo posible, que no perdonan un vehículo mal estimado.

**Algo que no se esperaba: con ruido de sensores casi no pierde** (condición `mj1s`, descriptivo):

| Condición | Reales | Filtro | `octava` |
|---|---|---|---|
| `mj0` | 90,3 % | 75,4 % | 89,9 % |
| `mj1` | 91,1 % | 75,8 % | 88,8 % |
| `mj2` | 87,2 % | 72,8 % | 73,6 % |
| `mj1s` (como `mj1`, con ruido de sensores) | 91,2 % | 89,8 % | 92,7 % |

- En `mj1s` pierde 1,4 puntos en lugar de 15, y en las tres semillas (89,8 / 82,9 / 89,4 % frente a 91,2 / 86,2 / 91,6 %).
- La única diferencia en el filtro es que ahí se le dice que los sensores tienen ruido (`sens=1`), y con eso admite más discrepancia entre lo que ve y lo que predice. El error en la distancia entre ejes baja de 0,18 a 0,11.
- **Lectura posterior, sin comprobar:** sin ese margen, el filtro es demasiado estricto para MuJoCo. Atribuye al vehículo (sobre todo a la distancia entre ejes) las diferencias entre esta física y su modelo simple. Darle siempre ese margen sería un cambio de ajuste elegido con el resultado delante: pide un experimento aparte con su confirmación en un examen nuevo.

**Lo que este resultado dice y no dice**

- El resultado del experimento 23 dependía de conocer el vehículo exacto. Sin eso, la octava ronda sigue siendo mejor en esta física.
- No dice que la vía esté cerrada: el modelo nunca se entrenó con parámetros equivocados. Quedan dos arreglos sin probar, entrenarlo recibiendo la estimación (o parámetros con ruido) y el margen del filtro.

## Uso

```bash
sbatch --job-name=lat24 --array=0-5 --export=ALL,TAREAS=cluster/tareas/lat24_dev.txt cluster/lote.sbatch
```

Los exámenes quedan en `runs/latente21/lat4f_pi_s<n>/` y `runs/latente21/lat4c_pi_s<n>/`.
