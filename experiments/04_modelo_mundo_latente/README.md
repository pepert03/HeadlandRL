# 04 · Modelo del mundo latente: escudo de seguridad y planificación

**Idea.** Extender el predictor JEPA de F a un **modelo del mundo** completo. Un estado latente (observación actual, geometría del mapa y resumen del historial) avanza con las acciones. Tiene además dos cabezas: **riesgo de choque** y **error respecto al objetivo**. Con él:

1. **Escudo** (`escudo.py`): la política propone una acción; el modelo imagina unos segundos manteniéndola y, si el riesgo predicho supera un umbral, elige entre alternativas la más segura y parecida a la propuesta. Es la versión segura y barata.
2. **Planificación MPPI** (`mppi.py`): sin política. Muestrea secuencias de acciones, las simula en el espacio latente y ejecuta la primera de la mejor (estilo PLDM / V-JEPA 2-AC, a escala minúscula). Es la versión ambiciosa.

## Pasos

```bash
# 1. datos: el profesor E (con la mu real) con ruido de exploración, en la biblioteca conjunta
uv run python experiments/04_modelo_mundo_latente/recoger_datos.py \
    --teacher runs/E/seed_0/best_model.zip --steps 1000000 --noise 0.3
# 2. entrenar el modelo (pérdida latente con objetivo EMA + choque + objetivo, multipaso)
uv run python experiments/04_modelo_mundo_latente/entrenar_modelo.py --data experiments/04_modelo_mundo_latente/datos.npz
# 3. evaluar en el examen
uv run python experiments/04_modelo_mundo_latente/escudo.py --policy runs/F/seed_0/student_best.pt \
    --model experiments/04_modelo_mundo_latente/modelo.pt --risk 0.3
uv run python experiments/04_modelo_mundo_latente/mppi.py --model experiments/04_modelo_mundo_latente/modelo.pt
```

## Comparación que se busca

PPO (F) · F + escudo · MPPI latente · Hybrid A* + seguidor (experimento 07), en las cinco situaciones del examen.

## Riesgos

- Con horizontes de 20 s, MPPI puro probablemente no llegue al objetivo. Por eso el coste usa la cabeza de distancia al objetivo y un horizonte corto con replanificación.
- El cómputo por paso (N secuencias × horizonte) hay que medirlo pensando en el ordenador del Twizy.
