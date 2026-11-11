# 09 · Solución híbrida: clásica + aprendida

**Motivación (9 nov 2026).** La política aprendida (E_pert) y la clásica (Hybrid A* + seguidor) fallan en escenarios distintos. Si en cada escenario se usara la que acierta, se completaría el 80 % del examen, frente al 57 % y el 66 % de cada una. Entrenar más o con una red mayor no subió el techo del oráculo.

## 1. Relevo sin entrenar (`hibrido.py`)

Conduce el clásico y pasa el control a la política aprendida, sin vuelta atrás, cuando:

- **sin_plan:** Hybrid A* no encuentra camino;
- **atascado:** en 6 s el vehículo no se ha movido más de 0,15 m;
- **desviado:** agotó las replanificaciones y sigue lejos del camino;
- **alarma** (opcional): la alarma de movimiento real del experimento 02 pasa de 0,2 durante 3 pasos. El umbral se eligió con los datos del experimento 02 para tener ≤ 5 % de falsas alarmas sin perturbaciones.

Los disparadores se fijaron antes de examinar. Condiciones (10 semillas; nivel de dinámica no modelada 0, 0,5 y 1):

| Nombre | Clásico | Aprendida | Alarma |
|---|---|---|---|
| `oraculo` | vehículo real | E_pert | no |
| `desplegable` | vehículo nominal | F_pert | no |
| `desplegable_alarma` | vehículo nominal | F_pert | sí |

**Criterio:** mejora si el éxito sobre factibles supera al de su mejor componente por separado (Welch, p < 0,05):
- `oraculo` frente al clásico real y E_pert;
- `desplegable` frente al clásico nominal y F_pert.

```bash
sbatch --array=0-9 --export=ALL,NAME=oraculo,CONFIG=configs/train_E_pert.yaml,SPEC="real:runs/E_pert/seed_SEED/best_model.zip" cluster/hibrido.sbatch
```

**Resultados (9 nov; `analizar.py`).** Éxito sobre factibles, media de 10 semillas; entre paréntesis clásico / aprendida:

| | nivel 0 | nivel 0,5 | nivel 1 |
|---|---|---|---|
| `oraculo` | **70,4 %** (66,4 / 57,1) | **65,1 %** (57,2 / 57,6) | 54,1 % (42,8 / 53,8) |
| `desplegable` | 63,2 % (55,0 / 58,1) | 60,0 % (47,2 / 57,9) | 52,0 % (33,6 / 53,2) |
| `desplegable_alarma` | 62,7 % (55,0 / 58,1) | 60,4 % (47,2 / 57,9) | 54,8 % (33,6 / 53,2) |

`oraculo` cumple el criterio a nivel 0 y 0,5 (frente a E_pert, Welch p = 0,007 y 0,043). Las versiones desplegables superan al clásico nominal (p < 0,001) pero no a F_pert (p ≥ 0,2). El disparador más frecuente es `atascado` (31–51 % de los episodios; rescata el 62–76 %).

## 2. Siguientes pasos

- **Selector al empezar (`selector.py`):** decide quién conduce a partir del viñedo, del vehículo (solo `oraculo`) y del plan inicial del clásico (margen, tramos, longitud). Si no elige la aprendida, conduce el relevo.
  - Se entrena con 400 escenarios de la biblioteca (`data/eval/selector_lib_v1.json`, nivel 0), no del examen.
  - Etiquetas: éxito del relevo y de la aprendida, cada uno como media de 10 semillas. Dos regresiones logísticas; elige la aprendida si p_aprendida − p_relevo > umbral, con el umbral elegido por validación cruzada.
  - Cadena en el clúster: `selector_relevo.sbatch` → `selector_ajuste.sbatch` → `hibrido.sbatch` con `:selector=experiments/09_hibrido/selector_<cond>.json` (condiciones `oraculo_selector` y `desplegable_selector`).
  - **Criterio (fijado antes de examinar):** mejora si supera al relevo de su misma versión (Welch, p < 0,05).
  - **Resultado (10 nov): no lo cumple.** `oraculo_selector` 70,6 / 64,6 / 54,4 % frente a 70,4 / 65,1 / 54,1 % del relevo (p ≥ 0,7); `desplegable_selector` 61,1 / 58,8 % frente a 63,2 / 60,0 % (p ≥ 0,24).
- **RL residual (`residual.py`):** el seguidor da la orden base y una política aprende a corregirla.
  - `E_res` (9 nov): peor que el clásico solo; 56,6 / 47,6 / 39,7 % a nivel 0 / 0,5 / 1 (clásico real 66,4 / 57,2 / 42,8 %).
  - Causa (`base_cero.py`, 40 escenarios de la biblioteca): al entrenar, el seguidor solo se reproyectaba sobre el plan, sin replanificar. Su orden base completa el 55 / 40 % frente al 80 / 57 % del clásico a nivel 0 / 0,5.
  - `E_res2` replanifica con Hybrid A* al desviarse (`replanificar: true`), como en el examen. Con ello la orden base iguala al clásico (80 / 65 %), pero el entrenamiento avanza a ~6 pasos/s (49 000 pasos en 2 h 20 min con 8 entornos) y se canceló. Haría falta una replanificación barata, por ejemplo reconectar con el plan con Reeds-Shepp.
