# 08 · JEPA v2: reajuste sin etiquetas a través de la estimación del vehículo

**Pregunta:** ¿puede un alumno JEPA corregir **sin etiquetas** su estimación del vehículo cuando éste se comporta distinto, y conducir mejor gracias a ello? En el experimento 01 no pudo.

## Por qué falló el experimento 01 (diagnóstico del 5 de noviembre)

El error de predicción de F_pert-JEPA era el mismo con y sin deslizamiento (0,009 frente a 0,009). El reajuste no tenía nada que corregir. Las causas:

1. **El objetivo se solapaba con lo que ya veía:** predecía el resumen de una ventana que compartía 24 de sus 32 filas con el historial de entrada.
2. **Nada obligaba a fijarse en la dinámica:** JEPA aprende lo que es fácil de predecir, y el deslizamiento no lo es.
3. **El reajuste no tocaba la estimación:** se reajustaba también el predictor, que podía absorber el cambio sin modificar los 7 números que recibe el oráculo.
4. **El oráculo no conocía la dinámica no modelada:** aunque el alumno detectara el deslizamiento, no tenía cómo comunicarlo.

## Diseño (JEPA v2, `jepa_mode: bottleneck`)

- **Predictor con cuello de botella físico.** Recibe solo:
  - la **estimación del vehículo** (lo que recibe el oráculo);
  - la observación actual;
  - las acciones de t a t+8.

  Con eso predice el resumen (codificador objetivo EMA) de las **8 filas siguientes**, sin solape con el historial. Para predecir bien necesita una buena estimación.
- **En entrenamiento** (simulación) el predictor aprende también con los parámetros reales. Así se convierte en un modelo del vehículo condicionado a ellos.
- **En el reajuste:** el predictor, la cabeza y el objetivo quedan **congelados**. Solo cambia el codificador del historial, con un ancla L2. Bajar el error obliga a mover la estimación.
- **Oráculo E_full:** conoce los 7 parámetros y también los 7 valores de la dinámica no modelada, sin resumen aprendido (E_lat salió inestable). Su alumno estima 14 números.

## Condiciones (10 semillas)

| Modelo | Qué es |
|---|---|
| E_full | Oráculo con los 14 números. ¿Saber la dinámica no modelada mejora sobre E_pert? |
| F_full | Alumno RMA de E_full (solo regresión) |
| F_full_jepa2 | Alumno JEPA v2 de E_full |
| F_pert_jepa2 | Alumno JEPA v2 de E_pert (7 números), para separar el efecto del diseño del de E_full |
| Estimador clásico | Mínimos cuadrados (`src/headland_rl/classical/identificacion.py`) con E_pert |

## Protocolo, fijado antes de ver resultados

- **Reajuste:** las tres perturbaciones del experimento 01. En cada una, 3 rondas de 40 episodios de la biblioteca de entrenamiento (sin etiquetas) y 300 pasos de gradiente. Se examina en los escenarios posibles de "dentro de distribución" y "OOD dinámica".
- **Medidas:**
  - éxito antes y después;
  - error de la estimación del vehículo antes y después (en simulación se conoce la verdad).
- **Criterio de éxito:** el reajuste mejora el éxito de forma significativa (t de Welch por semillas, p < 0,05) en al menos una perturbación, sin empeorar las demás. El error de estimación debe bajar en la misma dirección; si no, la mejora no se debe a lo que se pretende.
- **Si no se cumple** se informa como resultado negativo. No se cambian las perturbaciones ni el examen para buscar uno positivo.

## Uso

```bash
uv run python experiments/08_jepa_cuello_botella/adaptar.py \
    --student runs/F_full_jepa2/seed_0/student_best.pt --config configs/train_F_full_jepa2.yaml \
    --perturbation slip_long=0.25 understeer=0.2
# en el CESGA, por semilla:
sbatch --array=0-9 --export=ALL,COND=F_full_jepa2 experiments/08_jepa_cuello_botella/cluster/tta2.sbatch
```
