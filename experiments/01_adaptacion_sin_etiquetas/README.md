# 01 · Adaptación sin etiquetas a dinámica no modelada

**Pregunta:** cuando el vehículo real se aparta del modelo (pendiente, deslizamiento en hierba, holgura de la dirección, retardos que el simulador no tiene), ¿puede el alumno JEPA reajustarse **solo con datos de conducción, sin conocer los parámetros**? RMA no puede, porque necesita etiquetas.

## Pasos

1. **Robustez sin adaptar.** `evaluar_no_modelada.py` examina E, F, F-JEPA, D y D con memoria en escenarios factibles con dinámica no modelada de nivel 0, 0.5 y 1:
   ```bash
   uv run python experiments/01_adaptacion_sin_etiquetas/evaluar_no_modelada.py \
       --models E=runs/E/seed_0/best_model.zip F=runs/F/seed_0/student_best.pt \
                Fj=runs/F_jepa/seed_0/student_best.pt D=runs/D/seed_0/best_model.zip \
       --levels 0 0.5 1
   ```
2. **Reajuste sin etiquetas** (test-time adaptation). `adaptar_sin_etiquetas.py` toma un alumno F-JEPA y un vehículo con una perturbación fija:
   - conduce N episodios y guarda solo las filas (observación y acción), sin parámetros;
   - reajusta el codificador minimizando la pérdida JEPA, con un ancla L2 a los pesos originales y solo en las últimas capas;
   - compara el éxito antes y después.
   ```bash
   uv run python experiments/01_adaptacion_sin_etiquetas/adaptar_sin_etiquetas.py \
       --student runs/F_jepa/seed_0/student_best.pt --config configs/train_F_jepa.yaml \
       --perturbation slip_long=0.25 understeer=0.2 --episodes 40
   ```
3. **Entrenar con perturbaciones** (control). [config_F_jepa_pert.yaml](config_F_jepa_pert.yaml) entrena F-JEPA con `unmodeled_level: 0.5` para ver si basta con aleatorizar también lo no modelado. El profesor E sigue sin verlo.

## Resultado que se busca

| | Nivel 0 | Nivel 1 sin adaptar | Nivel 1 + reajuste sin etiquetas |
|---|---|---|---|
| F (RMA) | ≈ E | cae | (no aplica: no tiene pérdida sin etiquetas) |
| F-JEPA | ≈ E | cae | **recupera parte** |

## Riesgos

- **Colapso o deriva del codificador.** Se mitiga con el ancla L2, el término de varianza y adaptando solo las últimas capas.
- **La pérdida JEPA baja pero la estimación de parámetros empeora.** Por eso se mide siempre el éxito, no solo la pérdida.
