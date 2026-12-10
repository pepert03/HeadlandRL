# Experimento 27 · Que decida el modelo del mundo: tres modelos latentes eligiendo con su propia imaginación

**Pregunta:** el experimento 26 mejoró a la octava ronda, pero quien imaginaba la maniobra era su simulador escrito a mano; del modelo del mundo solo se usaba la política. ¿Se consigue lo mismo (más maniobras, menos choques, sin depender de la repetición) si quien imagina y elige es el propio modelo del mundo aprendido?

**De dónde sale.** Experimento 26 (no confirmado por choques) y la indicación del 3 de diciembre de 2026: "queremos que sea modelo de mundo".

## Qué se sabe antes de empezar (conjunto de desarrollo, experimentos 25 y 26)

- **Entre los tres modelos del experimento 25 hay margen:** alguno de los tres completa el 95,3 % de las maniobras posibles (cada uno por separado: 82,5 %, 86,4 % y 90,1 %); los tres chocan a la vez solo en el 3,8 % de los escenarios (alguno choca en el 24,3 %).
- **Los choques del modelo latente solo están sobre todo en las maniobras imposibles:** intenta la maniobra y choca en el 32–60 % de ellas (la octava ronda, en el 6 %). En las posibles choca en el 7–14 % (la octava ronda, en el 9 %).

## Qué se prueba (fijado el 3 dic 2026, antes de lanzar)

No se entrena nada. Se usan los tres modelos del experimento 25 (`runs/latente25`) juntos (`latente.py`, varios modelos separados por `+`):

- **En cada decision (cada 0,5 s), cada modelo propone la orden de su política.** Son 3 propuestas.
- **Cada modelo puntúa las 3 propuestas imaginando en su propio latente:** da esa orden, sigue con su política durante `im` decisiones usando su dinámica, su recompensa y su predicción de final aprendidas, y cierra con su valor aprendido (`Agente.valor_imaginado`).
- **Se da la propuesta con mejor nota.** La nota junta las de los 3 modelos: la media, o la del más pesimista (`elige=min`).
- **No interviene el simulador escrito a mano.** Lo único que no es aprendido es el filtro de partículas que estima los 4 parámetros del vehículo, el mismo de los experimentos 24–26.

| Nombre | Imagina | Junta las notas con |
|---|---|---|
| `cm0` / `cp0` | nada: solo el valor aprendido | la media / el más pesimista |
| `cm3` / `cp3` | 3 decisiones (1,5 s; el horizonte con el que se entrenó) | la media / el más pesimista |
| `cm10` / `cp10` | 10 decisiones (5 s) | la media / el más pesimista |

- **Por qué puede funcionar:** un modelo que va a chocar debería darse a sí mismo peor nota que otro que no, y basta con que uno de los tres sepa hacer la maniobra.
- **Por qué puede no funcionar:** en los experimentos 21–25 imaginar en el latente nunca mejoró a la política sola; cambiar de modelo a mitad de maniobra puede romperla; y los modelos no han visto maniobras imposibles, así que pueden no reconocerlas.

## Con qué se compara

`dev_set_v2`, `mj1` y `mj2` juntas, McNemar exacto escenario a escenario. Criterio de siempre: **supera** si completa al menos 1,5 puntos más con p < 0,05 y no choca en más escenarios con p < 0,05; **no llega** si completa menos con p < 0,05; **empata** en otro caso.

- **Variante elegida:** la que menos escenarios con choque tenga entre las que completen al menos el 86,4 % (lo que el modelo mediano solo); si ninguna llega, la que más complete. Las preguntas se responden con ella.
- **P1 · ¿Aporta juntar los modelos y elegir imaginando?** Frente a `lat5f_pi` semilla 1 (el modelo mediano: 86,4 %; 10,8 % de choques) y, como descripción, frente a la mejor semilla (90,1 %; 10,0 %).
- **P2 · ¿Aporta imaginar, o basta el valor aprendido?** `cm3` frente a `cm0` y `cp3` frente a `cp0`; `cm10` y `cp10` como descripción.
- **P3 · ¿Hay candidato a mejor modelo en esta física?** Las mismas tres condiciones del experimento 26: supera a `octava` (81,2 %; 8,6 %) con el criterio; su porcentaje de choques no es mayor que el de `octava`, sin test; y no "no llega" frente a `oct_sin` (87,0 %; 7,9 %). Si la variante elegida las cumple, se confirma una sola vez en un examen nuevo (`eval_set_v8`, semilla 2035, 1 200 escenarios), con la regla del experimento 26.
- **Segunda tanda, prevista desde ahora:** si la variante elegida no cumple la condición de choques, se le añade una regla para no intentar o abandonar la maniobra a partir de lo que el propio modelo del mundo predice (su nota y la discrepancia entre los tres modelos, que se guardan en esta tanda). La regla y su umbral se fijarán en este README antes de lanzarla.
- **Se da además:** choques por separado en maniobras posibles e imposibles, cuánto conduce cada modelo, cuántas veces cambia, el tiempo por decisión y el desglose por terreno y tipo de escenario.

**Cautelas escritas antes de ver nada:**

- Seis variantes en un mismo conjunto: la elegida sale favorecida. Por eso lo que decide es el examen nuevo.
- En el experimento 25 una ventaja de 5 puntos en desarrollo se quedó en 1,6 en el examen; en el 26, los choques no se repitieron.
- Todo sigue medido solo en MuJoCo.

## Primera tanda: resultado (3 dic 2026)

**En una línea:** el conjunto de modelos del mundo, eligiendo con su propia imaginación, completa el 93,1 % de las maniobras posibles, más que todo lo anterior; se queda a 0,3 puntos de la condición de choques (8,9 % frente a 8,6 %), por las maniobras imposibles.

Los seis exámenes acabaron bien. `dev_set_v2`, `mj1` y `mj2` juntas:

| Modelo | Completa | Choca | Choca en posibles | Choca en imposibles | Tiempo por decisión |
|---|---|---|---|---|---|
| `octava` | 81,2 % | 8,6 % | 8,8 % | 6,3 % | 210 ms |
| `oct_sin` | 87,0 % | 7,9 % | 7,4 % | 12,7 % | 139 ms |
| `oct0_lat` (experimento 26) | 91,3 % | 8,3 % | 6,2 % | 26,2 % | 153 ms |
| `lat5f_pi`, semilla 1 / semilla 2 | 86,4 / 90,1 % | 10,8 / 10,0 % | 8,3 / 7,4 % | 32,5 / 32,5 % | |
| `cm0` / `cp0` (sin imaginar) | 89,3 / 90,0 % | 12,8 / 10,9 % | 8,7 / 7,4 % | 47,6 / 41,3 % | 39 ms |
| `cm3` / `cp3` (1,5 s) | 92,5 / 92,3 % | 9,0 / 9,4 % | 6,4 / 6,2 % | 31,0 / 36,5 % | 47 ms |
| `cm10` / **`cp10`** (5 s) | 92,6 / **93,1 %** | 9,2 / **8,9 %** | 5,6 / **5,4 %** | 39,7 / 38,9 % | 57 ms |

- **Variante elegida: `cp10`** (la que menos escenarios con choque tiene entre las que pasan del 86,4 %: 107).
- **P1 · ¿Aporta juntar los modelos y elegir imaginando? Sí: supera.** Frente al modelo mediano solo, +6,7 puntos (95 escenarios a favor, 23 en contra, p < 0,0001) y menos choques (8,9 % frente a 10,8 %, p = 0,04). Supera también a la mejor semilla sola (90,1 %).
- **P2 · ¿Aporta imaginar? Sí, por primera vez en esta línea.** `cm3` frente a `cm0`: +3,2 puntos (p = 0,0001) y menos choques (9,0 % frente a 12,8 %, p < 0,0001). `cp3` frente a `cp0`: +2,2 puntos (p = 0,009). Imaginar 5 s en lugar de 1,5 s añade poco (menos de un punto).
- **P3 · ¿Candidato? No, por 0,3 puntos de choques.** `cp10` supera a `octava` (+11,9 puntos; 141 / 13, p < 0,0001) y a `oct_sin` (+6,1; p < 0,0001), pero choca en el 8,9 % de los escenarios y `octava` en el 8,6 %.
- **Dónde están los choques:** en las maniobras posibles `cp10` choca menos que nadie (5,4 %; `octava` 8,8 %). En las imposibles las intenta y choca en el 38,9 % (`octava` 6,3 %).
- **Los tres modelos conducen a partes iguales** (un tercio de las decisiones cada uno) y el elegido cambia en la mitad de las decisiones, sin que eso rompa la maniobra.
- **Por terreno** (`cp10`, con choques entre paréntesis): `mj0` 94,6 (5,2) %; `mj1` 95,9 (5,8) %; `mj2` 90,3 (12,0) %; `mj1s` 95,2 (5,5) %.

## Segunda tanda (fijada el 3 dic 2026, antes de lanzarla)

Como estaba previsto, a `cp10` se le añade una regla para no intentar o abandonar la maniobra con lo que el propio modelo del mundo predice.

**Qué se ha mirado en la primera tanda para fijarla** (`cp10`, mismos episodios):

- **La nota que los modelos dan a la orden elegida en la primera decisión distingue las maniobras imposibles** (área bajo la curva 0,90) y los episodios que acaban en choque (0,82). La discrepancia entre los tres modelos no distingue nada (0,37–0,47) y no se usa.
- **La nota mínima a lo largo del episodio** también (0,84 para choques): por debajo de −10 quedan el 37 % de los episodios con choque y el 1,4 % de los que acaban bien; por debajo de −5, el 45 % y el 2,8 %.
- **Cuenta hecha con esos episodios** (no intentar si la primera nota queda por debajo del umbral): con 4, 92,6 % completadas y 7,4 % de choques; con 6, 91,7 % y 6,5 %; con 9, 90,5 % y 5,5 %. Son cuentas sobre los mismos datos con los que se eligen los umbrales: optimistas.

**Reglas** (`latente.py`, opciones `veto` y `aborta`; la nota es la media de los tres modelos para la orden elegida):

- **No intentar (`veto=u`):** si en la primera decisión la nota queda por debajo de u, el vehículo no arranca.
- **Abandonar (`aborta=u`):** si más tarde cae por debajo de u, frena y se queda parado.

| Nombre | Regla |
|---|---|
| `cp10_v4` / `cp10_v6` / `cp10_v9` | no intentar por debajo de 4 / 6 / 9 |
| `cp10_v4a` | no intentar por debajo de 4 y abandonar por debajo de −10 |
| `cp10_v6a` | no intentar por debajo de 6 y abandonar por debajo de −5 |

- **Candidato:** entre las variantes que cumplan las tres condiciones de P3 **y además choquen como mucho en el 6,6 %** de los escenarios (2 puntos menos que `octava`: en el experimento 26 los choques subieron 1,5 puntos del conjunto de desarrollo al examen), la que más maniobras complete. Si ninguna baja del 6,6 %, la que menos choque entre las que cumplan las tres condiciones.
- **Confirmación, una sola vez:** `eval_set_v8` (semilla 2035, 1 200 escenarios), `mj1` y `mj2`. Se confirma si completa al menos 1,5 puntos más que `octava` con p < 0,05 y su porcentaje de choques no es mayor que el de `octava`, sin test. Frente a `oct_sin` se informa.
- **No hay tercera tanda.**

## Segunda tanda: resultado (3 dic 2026)

**En una línea:** la regla hace lo previsto; el candidato es `cp10_v4a`, con 91,8 % de maniobras y 6,1 % de choques.

Los cinco exámenes acabaron bien. `dev_set_v2`, `mj1` y `mj2` juntas:

| Variante | Completa | Choca | Choca en posibles | Choca en imposibles | No arranca (posibles / imposibles) | Abandona (posibles / imposibles) |
|---|---|---|---|---|---|---|
| `octava` | 81,2 % | 8,6 % | 8,8 % | 6,3 % | | |
| `cp10` | 93,1 % | 8,9 % | 5,4 % | 38,9 % | | |
| `cp10_v4` | 92,6 % | 7,7 % | 5,2 % | 28,6 % | 0,7 / 22,2 % | |
| `cp10_v6` | 91,7 % | 6,8 % | 4,8 % | 23,0 % | 2,0 / 30,2 % | |
| `cp10_v9` | 90,3 % | 5,9 % | 4,5 % | 18,3 % | 4,1 / 42,9 % | |
| **`cp10_v4a`** | **91,8 %** | **6,1 %** | 4,2 % | 22,2 % | 0,7 / 22,2 % | 2,7 / 13,5 % |
| `cp10_v6a` | 89,9 % | 5,4 % | 4,1 % | 16,7 % | 2,0 / 30,2 % | 3,4 / 14,3 % |

- **Las cuentas previas se cumplieron:** para no intentar con 4, 6 y 9 se esperaban 92,6 / 91,7 / 90,5 % y 7,4 / 6,5 / 5,5 % de choques.
- **Las cinco variantes cumplen las tres condiciones de P3.** Chocan como mucho en el 6,6 %: `cp10_v9`, `cp10_v4a` y `cp10_v6a`. De ellas, la que más completa es **`cp10_v4a`**: candidato.
- **`cp10_v4a` frente a `octava`:** +10,6 puntos (136 escenarios a favor, 22 en contra, p < 0,0001) y menos choques (6,1 % frente a 8,6 %; 53 / 83, p = 0,013). Frente a `oct_sin`: +4,8 puntos (p < 0,0001), choques 6,1 % frente a 7,9 % (p = 0,07).
- **Lo que cuesta la regla:** 1,3 puntos de maniobras frente a `cp10` (14 escenarios).
- **Por terreno** (`cp10_v4a`, choques entre paréntesis): `mj0` 93,5 (3,7) %; `mj1` 94,2 (3,2) %; `mj2` 89,4 (9,0) %; `mj1s` 93,3 (3,0) %.

## Confirmación en `eval_set_v8` (3 dic 2026)

**En una línea: confirmado.** En un examen nuevo, `cp10_v4a` completa el 89,3 % de las maniobras posibles frente al 82,1 % de `octava`, y choca en menos escenarios (6,8 % frente a 8,9 %).

El examen y los cinco trabajos acabaron bien. `eval_set_v8` (semilla 2035; 1 087 escenarios posibles de 1 200), `mj1` y `mj2` juntas:

| Modelo | Completa | Choca | Choca en posibles | Choca en imposibles | Tiempo por decisión (mediana) |
|---|---|---|---|---|---|
| `octava` | 82,1 % | 8,9 % | 8,6 % | 11,5 % | 206 ms |
| `oct_sin` | 85,7 % | 9,0 % | 8,4 % | 14,6 % | 143 ms |
| **`cp10_v4a`** | **89,3 %** | **6,8 %** | 5,4 % | 20,8 % | 54 ms |

- **Frente a `octava` (decide): confirmado.** +7,3 puntos (219 / 61, p < 0,0001) y un porcentaje de choques menor: 6,8 % frente a 8,9 % (110 / 159, p = 0,003).
- **Frente a `oct_sin` (se informa): supera.** +3,6 puntos (161 / 82, p < 0,0001) y menos choques (6,8 % frente a 9,0 %, p = 0,001).
- **Lo que baja respecto a desarrollo:** de 91,8 % a 89,3 % en maniobras y de 6,1 % a 6,8 % en choques. La ventaja sobre `octava` pasa de 10,6 a 7,3 puntos.
- **Por terreno:** casi toda la ventaja está en el terreno difícil. `mj2`: 86,1 % frente a 73,3 % (+12,8; choques 9,7 % frente a 13,4 %). `mj1`: 92,5 % frente a 90,8 % (+1,7, p = 0,056; choques 4,0 % frente a 4,3 %).
- **Por tipo de escenario** (`octava` / `oct_sin` / `cp10_v4a`, choques entre paréntesis): `id` 81,4 (7,5) / 85,2 (7,9) / 90,5 (3,5) %; `ood_geometry` 91,4 (3,8) / 95,0 (2,7) / 96,0 (1,5) %; `ood_dynamics` 77,7 (10,4) / 84,5 (7,5) / 84,9 (11,2) %; `ood_joint` 87,0 (4,6) / 89,9 (4,4) / 86,8 (6,7) %; `feasibility_edge` 62,1 (19,0) / 62,5 (23,8) / 86,2 (12,2) %.
- **Dónde no gana:** con viñedo y vehículo no vistos a la vez (`ood_joint`) empata en maniobras y choca algo más, y con vehículos no vistos choca como `octava` o algo más. En las maniobras imposibles sigue chocando más (20,8 % frente a 11,5 %).
- **La regla en el examen:** no arranca en el 1,5 % de las posibles y el 21,2 % de las imposibles; abandona en el 1,7 % y el 18,6 %.

## Conclusión

- **Es el primer modelo aprendido de principio a fin que supera a la octava ronda en un examen nuevo, en maniobras y en choques a la vez,** y decide en la cuarta parte del tiempo. Quien imagina y elige es el modelo del mundo; del simulador escrito a mano no usa nada.
- **Qué lo ha hecho posible:** juntar tres modelos (+3 a +7 puntos sobre uno solo), elegir imaginando en el latente (+2 a +3 sobre el valor aprendido) y dejar que la nota del propio modelo decida cuándo no intentar la maniobra (−2,8 puntos de choques por −1,3 de maniobras).
- **Lo que no es:**
  - No es todavía el mejor modelo del proyecto. Está entrenado y medido solo en MuJoCo; la octava ronda se adoptó con un criterio de seguridad en el simulador propio, donde este modelo no se ha medido.
  - No es una comparación entre iguales: el modelo latente se entrenó en MuJoCo y la octava ronda no la ha visto.
  - El filtro que estima los 4 parámetros del vehículo sigue siendo el de la octava ronda, con su modelo de vehículo escrito a mano.
  - Los umbrales de la regla salen de `dev_set_v2`; en otra física o con otra recompensa habría que volver a fijarlos.
- **Lo siguiente que pediría este resultado:** entrenar los modelos viendo maniobras imposibles (ahora no las han visto, y por eso chocan en una de cada cinco), y medirlo en el simulador propio.
- **`eval_set_v8` queda usado.** No se ha tocado nada después de verlo.

## Uso

```bash
sbatch --job-name=con27 --array=0-5 --export=ALL,TAREAS=cluster/tareas/con27_dev.txt cluster/lote.sbatch
sbatch --job-name=con27b --array=0-4 --export=ALL,TAREAS=cluster/tareas/con27_t2.txt cluster/lote.sbatch
# confirmación: examen nuevo y exámenes
sbatch --job-name=gen8 --array=0 --export=ALL,TAREAS=cluster/tareas/con27_v8_gen.txt cluster/lote.sbatch
sbatch --job-name=con27c --array=0-4 --export=ALL,TAREAS=cluster/tareas/con27_conf.txt cluster/lote.sbatch
```

Los exámenes quedan en `runs/conjunto27/`.
