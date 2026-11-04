# 07 · Benchmark público HeadlandTurn

**Idea.** Publicar el entorno, el protocolo de examen y todas las líneas base como benchmark, para que otros puedan comparar métodos de adaptación en maniobras agrícolas con marcha atrás.

## Qué incluye

- **Entorno** `HeadlandTurn-v0`: bicicleta con retardos de primer orden, cambio de marcha con latencia, huella completa y dinámica no modelada opcional.
- **Protocolo:** 300 escenarios fijos en cinco situaciones (dentro de distribución, OOD de geometría, de dinámica y conjunta, frontera de factibilidad) más el diagnóstico nominal. Intervalos de Wilson. Reconocer un caso imposible = no chocar en él.
- **Pista extra:** "dinámica no modelada" (experimento 01), niveles 0,5 y 1.
- **Líneas base:**
  - A–F, D con memoria y F-JEPA;
  - **clásica:** Hybrid A* (con los parámetros reales, o con los nominales del Twizy) + pure pursuit con lógica de marcha ([clasico.py](clasico.py)).

## Uso

```bash
# evaluar todas las entradas de benchmark.yaml y escribir la clasificación
uv run python experiments/07_benchmark/ejecutar_benchmark.py --entries experiments/07_benchmark/benchmark.yaml
# solo la línea base clásica
uv run python experiments/07_benchmark/ejecutar_benchmark.py --only clasico_real clasico_nominal
# paquete de datos para publicar (escenarios de examen, bibliotecas, configuraciones)
uv run python experiments/07_benchmark/exportar_paquete.py --out dist/headlandturn_benchmark.zip
```

**Salida:** `experiments/07_benchmark/resultados/clasificacion.md`, con el éxito en los factibles por situación, los choques, el tiempo, los tramos, la suavidad y el reconocimiento de imposibles.

## Cómo añadir un método

Una entrada en `benchmark.yaml` con `type: sb3` (modelo .zip), `type: student` (alumno .pt del paso F) o `type: python` (`modulo:funcion` que recibe el entorno y devuelve la política).
