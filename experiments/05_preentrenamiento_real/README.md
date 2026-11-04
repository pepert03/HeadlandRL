# 05 · Preentrenar el codificador con registros reales del Twizy

**Idea.** El CAR tiene horas de registros del Twizy en el viñedo (RTK-GNSS, odometría y órdenes). Sin etiquetas de parámetros no sirven para RMA, pero sí para **preentrenar el codificador del historial con JEPA**. Después, F se entrena encima, congelando o no el codificador. Si el codificador ya "ha visto" el vehículo real, el hueco sim-real debería ser menor.

## Formato de los registros

Un CSV por recorrido (a ~10 Hz o más; se remuestrea a 0,1 s), con estas columnas:

| Columna | Unidad | Origen típico en ROS |
|---|---|---|
| `t` | s | marca de tiempo |
| `x`, `y` | m (UTM o local) | RTK-GNSS / `odom` |
| `yaw` | rad | GNSS doble antena / IMU |
| `v` | m/s (con signo) | odometría de ruedas |
| `delta` | rad | sensor de dirección (si no hay, se estima con `yaw_rate·L/v`) |
| `v_cmd`, `delta_cmd` | m/s, rad | `cmd_vel` traducido a velocidad y ángulo |
| `gear` | +1 / −1 | estado de marcha (si no hay, se deduce del signo de `v`) |

Con `rostopic echo -b fichero.bag -p /topic > topic.csv` se exporta cada topic; el script los une por tiempo si se le pasan por separado (`--topics`).

## Pasos

```bash
# 1. convertir registros -> filas (obs base + acción) en el formato del alumno
uv run python experiments/05_preentrenamiento_real/convertir_registros.py \
    --csv registros/*.csv --out experiments/05_preentrenamiento_real/real.npz
# 2. preentrenar codificador + predictor con JEPA (real + simulado, sin etiquetas)
uv run python experiments/05_preentrenamiento_real/preentrenar_jepa.py \
    --real experiments/05_preentrenamiento_real/real.npz --sim-steps 500000 \
    --out experiments/05_preentrenamiento_real/encoder.pt
# 3. paso F encima del codificador preentrenado (congelado o reajustable)
uv run python scripts/train_F.py --config configs/train_F_jepa.yaml --seed 0 \
    --init-encoder experiments/05_preentrenamiento_real/encoder.pt --condition F_jepa_pre
```

**Marco de referencia.** El objetivo de cada tramo se fija *a posteriori* (*hindsight*): la pose al final del tramo. El origen y la orientación se normalizan para que el tramo empiece en (0, 0) mirando a +y, como en el simulador.

## Medidas

- Eficiencia de muestra de F, con y sin preentrenamiento (éxito frente a iteraciones de DAgger).
- Error de predicción JEPA en registros reales reservados: una medida directa del hueco sim-real.
