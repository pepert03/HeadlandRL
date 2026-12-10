# Experimento 28 · Los modelos del mundo entrenados viendo maniobras imposibles

**Pregunta:** el conjunto de modelos del mundo del experimento 27 supera a la octava ronda, pero en las maniobras imposibles choca en una de cada cinco (20,8 % en el examen, frente a 11,5 %). Sus modelos nunca vieron una maniobra imposible. Si se entrenan viéndolas, ¿aprenden a reconocerlas y chocan menos, sin perder maniobras?

**De dónde sale.** Experimento 27 (`cp10_v4a`, confirmado en `eval_set_v8`). Entrenamiento pedido el 3 de diciembre de 2026.

## Qué se sabe antes de empezar

- **Los imposibles del examen salen casi todos de una esquina de los rangos de entrenamiento:** cabecera estrecha (3–6 m), vehículo largo (1,8–2,0 m entre ejes) y poco giro (20–26°). Es la familia `feasibility_edge`: 52 de los 63 escenarios imposibles de `dev_set_v2`.
- **Al entrenar, esa esquina casi no aparece:** de 2 000 escenarios muestreados para la biblioteca `joint_c6_v1`, 37 eran imposibles (1,9 %), y se descartaban por no tener camino guía.
- **La recompensa ya distingue lo que se quiere, sin tocarla:** en un escenario sin camino guía, quedarse parado vale −50 y chocar unos −60; completar una maniobra posible, del orden de +100.

## Qué se entrena (fijado el 4 dic 2026, antes de lanzar)

Lo mismo que el experimento 25 (modelo pequeño, segunda tanda, recibe el vehículo estimado por el filtro), con **una sola diferencia: la biblioteca de entrenamiento** (`configs/train_lat_mj_c6b.yaml`).

- **Biblioteca nueva, `joint_c6_borde_v1`:** los 1 963 escenarios de `joint_c6_v1` más 1 000 muestreados en la esquina difícil (`build_scenario_library.py --borde --inviables`, semilla 28), **incluidos los que no tienen maniobra conocida**. Se espera que la mitad de los nuevos sean imposibles: en torno al 17 % de los episodios de entrenamiento.
- **En un escenario sin maniobra conocida** no hay camino guía: no hay recompensa de progreso y el episodio empieza siempre en la salida (`headland_env.py`). Lo demás, igual.
- **Presupuesto:** 3 semillas, un trabajo de 5,3 horas cada una, modelo del final. Sin ampliación.
- **Al conducir,** los tres modelos van juntos como en el experimento 27 (imaginan 5 s, nota del más pesimista).

**Cautela principal, escrita antes de ver nada:** la esquina difícil se muestrea igual que la familia `feasibility_edge` del examen (otra semilla, dentro de los rangos de entrenamiento). Los escenarios no se repiten, pero el modelo nuevo ha practicado justo ese tipo de escenario y ni la octava ronda ni el modelo del experimento 27 lo hicieron. Lo que se mide es si practicar ayuda, no una comparación entre iguales.

**Biblioteca generada (4 dic 2026):** 2 963 escenarios, 509 sin maniobra conocida (17,2 %, lo previsto). Los tres entrenamientos arrancaron a las 9:43.

## Con qué se compara

`dev_set_v2`, `mj1` y `mj2` juntas, McNemar exacto escenario a escenario. Referencia: `cp10_v4a` del experimento 27 (91,8 % de maniobras posibles; choques en el 6,1 % de los escenarios, en el 22,2 % de los imposibles).

| Nombre | Qué es |
|---|---|
| `dq10` | el conjunto nuevo, sin regla de parar |
| `dq10_v4a` | con la regla del experimento 27 tal cual (no arranca con nota bajo 4, abandona bajo −10) |
| `dq10_cal` | con los umbrales recalculados para los modelos nuevos, con una cuenta fija: no arranca por debajo de la nota que deja fuera al 0,7 % de los episodios posibles de `dq10`; abandona por debajo de la nota mínima que deja fuera al 1,4 % de sus episodios completados. Son las fracciones que tenía `cp10_v4a`. Se lanza después de `dq10`, sin más elección |

- **P1 · ¿Reconocen los modelos las maniobras imposibles?** Choques de `dq10` en los escenarios imposibles frente a `cp10` (38,9 %), y cuánto distingue su nota inicial los imposibles (0,90 en el experimento 27). Descriptivo.
- **P2 · ¿Mejora al modelo del experimento 27?** Una variante **mejora** a `cp10_v4a` si no "no llega" en maniobras (no completa menos con p < 0,05) y choca en menos escenarios con p < 0,05; o si cumple el criterio de siempre de "supera" (al menos 1,5 puntos más con p < 0,05 y no más choques con p < 0,05).
- **Candidato:** entre las variantes que mejoran, la que choque en menos escenarios. Se confirma una sola vez en un examen nuevo (`eval_set_v9`, semilla 2036, 1 200 escenarios) frente a `cp10_v4a`, con la misma regla de P2 (decide), y frente a `octava` (se informa).
- **Se da además:** cada modelo nuevo por separado (`lat6f_pi`), choques en posibles e imposibles, cuántas veces no arranca o abandona, la curva de entrenamiento y el desglose por terreno y tipo de escenario.
- **No hay más tandas.**

**Otras cautelas:**

- Con un 17 % de episodios sin recompensa de progreso, los modelos ven menos maniobras posibles en las mismas horas: pueden completar menos.
- Entre repeticiones del experimento 25 hubo 8 puntos de diferencia; aquí van las tres juntas, pero el conjunto también puede salir peor por azar del entrenamiento.
- Todo sigue medido solo en MuJoCo.

## Resultado (7 dic 2026)

**En una línea:** practicar con maniobras imposibles enseña a los modelos del mundo a reconocerlas (chocan mucho menos en ellas), pero pierden algo en las posibles; ninguna variante mejora al modelo del experimento 27, así que no hay candidato ni examen nuevo.

Los tres entrenamientos (5,3 h cada uno) y los seis exámenes acabaron bien. `dev_set_v2`, `mj1` y `mj2` juntas (1 074 maniobras posibles, 1 200 escenarios):

| Modelo | Completa | Choca | Choca en posibles | Choca en imposibles | No arranca (posibles / imposibles) |
|---|---|---|---|---|---|
| `octava` | 81,2 % | 8,6 % | 8,8 % | 6,3 % | |
| `cp10` (exp. 27, sin regla) | 93,1 % | 8,9 % | 5,4 % | 38,9 % | |
| **`cp10_v4a`** (exp. 27, referencia) | **91,8 %** | **6,1 %** | 4,2 % | 22,2 % | |
| `lat6f_pi`, semillas 0 / 1 / 2 | 86,8 / 85,4 / 80,3 % | 9,8 / 6,7 / 10,8 % | 8,8 / 5,7 / 9,4 % | 18,3 / 15,1 / 22,2 % | |
| `dq10` (sin regla) | 90,1 % | 9,0 % | 6,8 % | 27,8 % | |
| `dq10_v4a` (regla del exp. 27) | 83,4 % | 4,2 % | 4,1 % | 5,6 % | 8,0 / 87,3 % |
| `dq10_cal` (regla recalculada) | 88,9 % | 5,6 % | 5,4 % | 7,1 % | 0,7 / 58,7 % |

- **Umbrales de `dq10_cal`**, con la cuenta fijada antes: no arranca por debajo de −3,47 y abandona por debajo de −16,45 (la cuenta optimista daba 88,9 % y 5,2 %).
- **P1 · ¿Reconocen las maniobras imposibles? Sí, mejor que antes.** Sin regla, `dq10` choca en el 27,8 % de los imposibles (`cp10`, 38,9 %), y la nota inicial distingue los imposibles mejor (área bajo la curva 0,95 frente a 0,90; nota mediana en imposibles −6,5 frente a 10,5). Con la regla recalculada choca solo en el 7,1 % de los imposibles, casi como la octava ronda (6,3 %).
- **P2 · ¿Mejora al modelo del experimento 27? No.**
  - `dq10`: no llega (90,1 % frente a 91,8 %; 27 escenarios a favor y 45 en contra, p = 0,04) y choca más (9,0 % frente a 6,1 %, p = 0,0002).
  - `dq10_v4a`: no llega (−8,4 puntos, p < 0,0001), aunque choca menos (4,2 %, p = 0,009). La regla del 27 no sirve tal cual: las notas de los modelos nuevos están en otra escala y no arranca en el 8 % de las posibles.
  - `dq10_cal`: no llega (−2,9 puntos; 25 / 56, p = 0,0008) y choca lo mismo (5,6 % frente a 6,1 %, p = 0,53).
- **Candidato: ninguno.** No se genera `eval_set_v9` (sigue sin usar).
- **Qué ha pasado:** los modelos nuevos completan menos maniobras posibles cada uno por separado (80–87 %, frente a 82–90 % en el experimento 25) y chocan algo más en ellas, que es la cautela escrita antes de lanzar: con los imposibles en la biblioteca ven menos maniobras posibles en las mismas horas. Lo ganado en los imposibles (15 puntos menos de choques con regla) se compensa con lo perdido en las posibles.
- **Frente a `octava`**, como descripción en el conjunto de desarrollo: `dq10_cal` completa 7,7 puntos más (125 / 42, p < 0,0001) y choca menos (5,6 % frente a 8,6 %, p = 0,002). No se confirma en examen nuevo porque no mejora a la referencia.
- **Por tipo de escenario** (`dq10_cal`, con choques entre paréntesis): dentro de distribución 90,4 (6,2) %; geometría nueva 99,2 (1,7) %; vehículo nuevo 81,7 (8,3) %; los dos 89,4 (5,0) %; al límite de lo posible 83,3 (8,0) %. En `cp10_v4a` el límite daba 84,4 % pero con 14,0 % de choques.
- **Por terreno** (`dq10_cal`): `mj0` 89,6 (5,0) %; `mj1` 90,5 (3,7) %; `mj2` 87,3 (7,5) %; `mj1s` 91,4 (4,2) %.
- **Curva de entrenamiento:** al final, éxito en los episodios de prueba del 72–79 % y choques del 14–18 % (experimento 25: 89–96 % y 4–7 %). No es comparable del todo, porque ahora una sexta parte de los episodios son imposibles y no se pueden completar, pero también apunta a que practican peor las posibles.

**Conclusión:** el modelo adoptado no cambia: en MuJoCo, el mejor modelo del mundo sigue siendo el del experimento 27 (`cp10_v4a`), y el adoptado en general sigue siendo la octava ronda hasta medirlo en el simulador propio. Lo que sí queda claro es que ver maniobras imposibles al entrenar hace que el modelo del mundo las reconozca; el coste está en las posibles, probablemente por tener menos tiempo de práctica en ellas.

## Uso

```bash
J1=$(sbatch --parsable --job-name=bib28 --array=0 --export=ALL,TAREAS=cluster/tareas/lat28_bib.txt cluster/lote.sbatch)
J2=$(sbatch --parsable --dependency=afterok:$J1 --job-name=lat28 --array=0-2 --export=ALL,TAREAS=cluster/tareas/lat28_entrenar.txt cluster/lote.sbatch)
sbatch --dependency=afterok:$J2 --job-name=lat28e --array=0-4 --export=ALL,TAREAS=cluster/tareas/lat28_dev.txt cluster/lote.sbatch
sbatch --job-name=lat28c --array=0 --export=ALL,TAREAS=cluster/tareas/lat28_cal.txt cluster/lote.sbatch  # dq10_cal, con los umbrales calculados de dq10
```

Los modelos quedan en `runs/latente28/seed_<n>/` y los exámenes en `runs/conjunto28/`.
