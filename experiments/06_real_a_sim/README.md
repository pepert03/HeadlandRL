# 06 · Del real al simulador: ajustar la física y los rangos de aleatorización

**Idea.** En vez de elegir a mano los rangos de aleatorización, se **ajustan a los registros reales**. Se reproducen en el simulador las órdenes registradas y se buscan los parámetros (los del vehículo y los de la dinámica no modelada) que mejor explican la trayectoria real. La dispersión de las mejores soluciones da rangos de aleatorización justificados.

## Pasos

```bash
# registros convertidos con experiments/05_preentrenamiento_real/convertir_registros.py
uv run python experiments/06_real_a_sim/ajustar_simulador.py \
    --real experiments/05_preentrenamiento_real/real.npz --iters 30 --pop 64
```

**Salidas** en `experiments/06_real_a_sim/resultados/`:
- `ajuste.json`: los mejores parámetros, la media y la desviación de la élite, y el error por iteración.
- `rangos_sugeridos.yaml`: los rangos de aleatorización (media ± 2σ de la élite, recortados a valores físicos), para pegar en `DomainRanges` o en una configuración nueva.
- `residuos.md`: el error de posición y de rumbo con los parámetros nominales del Twizy y con los ajustados. Si el ajustado sigue teniendo error grande, hay física que ni siquiera la dinámica no modelada explica.

**Método.** *Multiple shooting*: el registro se corta en ventanas de 5 s; cada una arranca del estado real (posición, rumbo, velocidad, dirección) y se simula en lazo abierto con las órdenes reales. La pérdida es el error medio de posición más el de rumbo. Se optimiza con el método de entropía cruzada (CEM), sin gradientes.

## Para la tesis

- Una tabla de "parámetros del Twizy medidos" frente a "supuestos": el retardo del cambio de marcha, el giro máximo, τ_v y τ_δ.
- Volver a entrenar D/E/F con los rangos ajustados y comparar en el vehículo real.
