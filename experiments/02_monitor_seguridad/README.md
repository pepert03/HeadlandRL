# 02 · El vehículo sabe cuándo no sabe: monitor de seguridad

**Idea.** El predictor JEPA del alumno predice cómo evolucionará su propio historial. Si la predicción falla mucho ("sorpresa"), la dinámica no es la esperada o la maniobra se está torciendo. Esa señal sirve para **abortar** (parar y pedir ayuda) antes de chocar.

**Sorpresa en el paso t** = 1 − coseno(predictor(z_{t−K}, acciones t−K..t−1), codificador(historial_t)), con K = 8 pasos (0,8 s).

## Scripts

- `sorpresa.py`: recorre el examen (con o sin dinámica no modelada) y guarda la sorpresa paso a paso. Calcula el AUC de la sorpresa máxima por episodio como detector de:
  1. choques,
  2. episodios con perturbación no modelada,
  3. escenarios imposibles (frontera de factibilidad).
  ```bash
  uv run python experiments/02_monitor_seguridad/sorpresa.py \
      --student runs/F_jepa/seed_0/student_best.pt --levels 0 1
  ```
- `abortar.py`: envuelve la política. Si la sorpresa supera un umbral durante `--patience` pasos seguidos, ordena parar. Mide el éxito, los choques y el **reconocimiento de casos imposibles** (la métrica que todas las políticas suspenden ahora) para varios umbrales.
  ```bash
  uv run python experiments/02_monitor_seguridad/abortar.py \
      --student runs/F_jepa/seed_0/student_best.pt --thresholds 0.05 0.1 0.2
  ```

## Resultado que se busca

- Un AUC > 0,8 para detectar choques al menos 1 s antes.
- Una curva éxito–seguridad: cuántos choques se evitan a cambio de cuántas maniobras abortadas sin necesidad.
