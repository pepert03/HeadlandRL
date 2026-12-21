"""Renames the results of runs made before the code base was translated to English.

Runs saved before version 1.0 use Spanish names for folders, files, CSV columns and JSON keys
(for example ``latente31/seed_0/modelo.pt`` or the column ``calle_motivo``). The analysis scripts
now read the English names. This script renames them in place, in a results folder that is not
part of the repository (``runs/`` by default):

  python scripts/migrate_legacy_runs.py runs            # shows what would change
  python scripts/migrate_legacy_runs.py runs --apply    # changes it and writes runs/legacy_migration.json

Only names are changed: numbers are left untouched. ``legacy_migration.json`` lists every renamed
path, so the change can be undone with ``--undo``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path

# former file or folder name -> current one
NAMES = {
    "E_busq_1": "E_search_1",
    "E_busq_2": "E_search_2",
    "E_busq_3": "E_search_3",
    "E_busq_4": "E_search_4",
    "E_busq_5": "E_search_5",
    "E_busq_6": "E_search_6",
    "E_busq_7": "E_search_7",
    "E_pert_gan": "E_pert_win",
    "E_pert_gan_lote": "E_pert_win_batch",
    "E_pert_grande": "E_pert_large",
    "E_pert_largas": "E_pert_long",
    "E_pert_largo": "E_pert_extended",
    "E_pert_lote": "E_pert_batch",
    "E_pert_lote_ancha": "E_pert_batch_wide",
    "E_pert_lote_ancha_kl": "E_pert_batch_wide_kl",
    "E_pert_margen": "E_pert_margin",
    "E_pert_ruido": "E_pert_noise",
    "E_pert_suave": "E_pert_smooth",
    "E_pert_suave2": "E_pert_smooth2",
    "E_pert_suave2_ft": "E_pert_smooth2_ft",
    "E_pert_suave_ft": "E_pert_smooth_ft",
    "E_pert_volante30": "E_pert_steer30",
    "E_pert_volante60": "E_pert_steer60",
    "FIN": "DONE",
    "F_pert_margen": "F_pert_margin",
    "F_pert_ruido": "F_pert_noise",
    "F_pert_suave": "F_pert_smooth",
    "F_pert_suave2": "F_pert_smooth2",
    "F_pert_suave2_ft": "F_pert_smooth2_ft",
    "F_pert_suave_ft": "F_pert_smooth_ft",
    "alumnos": "students",
    "ambas": "both",
    "bombilla": "bulb",
    "calibracion": "calibration",
    "candidato": "candidate",
    "candidato_sr": "candidate_nostop",
    "clasico": "classical",
    "clasico_ls": "classical_ls",
    "clasico_nominal": "classical_nominal",
    "clasico_real": "classical_true",
    "comparar_estimadores": "compare_estimators",
    "con_recorte": "with_clipping",
    "datos": "data",
    "desplegable": "deployable",
    "destilado": "distilled",
    "elegida.txt": "chosen.txt",
    "elegida_opt.txt": "chosen_opt.txt",
    "elegido_lat.txt": "chosen_lat.txt",
    "enorme": "huge",
    "entrenamiento.json": "training.json",
    "entrenamiento.log": "training.log",
    "entrenar.log": "train_latent.log",
    "escudo": "shield",
    "examen.log": "exam.log",
    "figuras_paper": "paper_figures",
    "galeria.pkl": "gallery.pkl",
    "galeria_B.pdf": "gallery_B.pdf",
    "galeria_B.tex": "gallery_B.tex",
    "galeria_C.pdf": "gallery_C.pdf",
    "galeria_C.tex": "gallery_C.tex",
    "generar.log": "generate.log",
    "geometria_ciego": "geometry_blind",
    "geometria_mapa": "geometry_map",
    "gps_ambas": "gps_both",
    "hibrido": "hybrid",
    "largo": "overhangs",
    "lento": "slow",
    "mapa": "local_map",
    "mejor": "best",
    "mejor71": "best71",
    "modelo.pt": "model.pt",
    "mundo": "world",
    "nada": "nothing",
    "nivel0": "level0",
    "nivel1": "level1",
    "niveles": "levels",
    "octava": "round8",
    "octava_sc": "round8_nocorr",
    "oraculo": "oracle",
    "oraculos": "oracles",
    "parada": "stop_alarm",
    "parada.txt": "stop.txt",
    "parada_calib": "stop_calib",
    "paredes6": "walls6",
    "paso_A.pdf": "step_A.pdf",
    "paso_A.tex": "step_A.tex",
    "paso_A_escena.pdf": "step_A_scene.pdf",
    "paso_A_escena.tex": "step_A_scene.tex",
    "paso_A_escena_3d.pdf": "step_A_scene_3d.pdf",
    "paso_A_escena_3d.tex": "step_A_scene_3d.tex",
    "planes": "plans",
    "planta.pkl": "topview.pkl",
    "planta_extra.pkl": "topview_extra.pkl",
    "portada.pkl": "cover.pkl",
    "posible.npz": "feasibility.npz",
    "predictor_fisico.pt": "physical_predictor.pt",
    "progreso.csv": "progress.csv",
    "prudente": "cautious",
    "reajuste.json": "finetune.json",
    "recogida.log": "collection.log",
    "recup_atras": "recovery_reverse",
    "regla.json": "rule.json",
    "reglas": "rules",
    "reserva.pkl": "pool.pkl",
    "reservada": "held_out",
    "reservada05": "held_out05",
    "reservada15": "held_out15",
    "reservada2": "held_out2",
    "residuo": "residual",
    "resultados.md": "results.md",
    "robustez": "robustness",
    "rollout_galeria.pdf": "rollout_gallery.pdf",
    "rollout_galeria.tex": "rollout_gallery.tex",
    "rollout_mejoras.pdf": "rollout_improvements.pdf",
    "rollout_mejoras.tex": "rollout_improvements.tex",
    "ronda1": "round1",
    "ronda2": "round2",
    "ronda3": "round3",
    "ronda4": "round4",
    "salidas": "starts",
    "sensores": "sensors",
    "sensores2": "sensors2",
    "sensores2b": "sensors2b",
    "sensores3": "sensors3",
    "sensores4": "sensors4",
    "septima": "seventh",
    "sin_recorte": "no_clipping",
    "sin_recorte.log": "no_clipping.log",
    "sinpol": "no_policies",
    "sonda.npz": "probe.npz",
    "sonda_dentro.npz": "probe_inside.npz",
    "sr_ss10": "nostop_ss10",
    "techo": "ceiling",
    "todos": "all",
    "traductor.pt": "translator.pt",
    "traductor_error_rel.npz": "translator_error_rel.npz",
    "tramos": "segments",
    "umbral.txt": "threshold.txt",
    "validacion": "validation",
    "validacion.log": "validation.log",
    "visualizacion.pkl": "visualisation.pkl",
    "F_pert_mundo": "F_pert_world",
    "F_sondeo": "F_probing",
    "abortar_nivel": "abort_level",
    "ancho10": "width10",
    "ancho14": "width14",
    "borde_v1": "edge_v1",
    "bulb_solo_v1": "bulb_only_v1",
    "cim_examen": "fnd_exam",
    "datos_t": "data_t",
    "desplegable_alarma": "deployable_alarm",
    "enorme_filtro": "huge_filter",
    "enorme_filtro_mu": "huge_filter_mu",
    "enorme_hip": "huge_hyp",
    "enorme_mapa": "huge_map",
    "entrenados": "trained",
    "entrenar_base2": "train_base2",
    "entrenar_base_t": "train_base_t",
    "examen_A_id_fallo": "exam_A_id_fail",
    "examen_A_nominal_fallo": "exam_A_nominal_fail",
    "examen_B_calle_estrecha_fallo": "exam_B_alley_narrow_fail",
    "examen_B_id_exito": "exam_B_id_success",
    "lar_lote": "long_batch",
    "lat35_examenes": "lat35_exams",
    "lat35_prueba_ex": "lat35_test_ex",
    "latente21_prueba": "latent21_test",
    "latente21b": "latent21b",
    "latente21c": "latent21c",
    "latente37": "latent37",
    "latente37c": "latent37c",
    "latente39": "latent39",
    "latente39_prueba": "latent39_test",
    "latente39t20": "latent39t20",
    "latente39t20i": "latent39t20i",
    "latente39t50": "latent39t50",
    "lote_ancha": "batch_wide",
    "mejor_h600": "best_h600",
    "modelo16": "model16",
    "modelo18": "model18",
    "monitor_mundo": "monitor_world",
    "mundo_calibrar": "world_calibrate",
    "mundo_datos": "world_data",
    "mundo_examen": "world_exam",
    "mundo_modelo": "world_model",
    "mundo_mppi": "world_mppi",
    "nov_ambas": "nov_both",
    "nov_lote": "nov_batch",
    "oblicuo_m10": "oblique_m10",
    "oblicuo_m20": "oblique_m20",
    "oblicuo_m30": "oblique_m30",
    "oblicuo_p10": "oblique_p10",
    "oblicuo_p20": "oblique_p20",
    "oblicuo_p30": "oblique_p30",
    "oct_sin": "oct_nocorr",
    "oraculo_todos": "oracle_all",
    "parada_calibrar": "stop_calibrate",
    "parada_examen": "stop_exam",
    "piloto": "pilot",
    "posible19": "feasible19",
    "predecir2_x2": "predict2_x2",
    "predecir_x1": "predict_x1",
    "predecir_x2": "predict_x2",
    "propio_ruido": "own_noise",
    "prueba29": "test29",
    "prueba29c": "test29c",
    "prueba30": "test30",
    "prueba30n": "test30n",
    "prueba31": "test31",
    "prueba32": "test32",
    "prueba38": "test38",
    "r1_180_campo": "r1_180_field",
    "r1_30_campo": "r1_30_field",
    "r2_180_campo": "r2_180_field",
    "r2_30_campo": "r2_30_field",
    "ra_techo": "ra_ceiling",
    "rapido": "fast",
    "recorte_filtro": "clipping_filter",
    "recup_todas": "recovery_all",
    "reserva15": "pool15",
    "reserva17": "pool17",
    "reserva35": "pool35",
    "riesgo_1": "risk_1",
    "robustez_entrenados": "robustness_trained",
    "robustez_ronda3": "robustness_round3",
    "ruido_sens0": "noise_sens0",
    "ruido_sens1": "noise_sens1",
    "selector_ajuste": "selector_fit",
    "selector_relevo": "selector_handover",
    "sr_techo": "nr_ceiling",
    "suave2_ft": "smooth2_ft",
    "suave_ft": "smooth_ft",
    "todos_hip": "all_hyp",
    "todos_sin_parar": "all_no_stopping",
    "tramos_w": "segments_w",
    "trazas_00": "traces_00",
    "trazas_03": "traces_03",
    "trazas_KK": "traces_KK",
    "perezoso05": "lazy05",
    "perezoso10": "lazy10",
    "guardia05": "guard05",
    "guardia10": "guard10",
    "guardia": "guard",
    "ciego": "blind",
    "prototipo": "prototype",
    "premio": "reward",
}

# former CSV column -> current one
COLUMNS = {
    "abortado": "aborted",
    "apertura": "swing_out",
    "calle_holgura": "alley_clearance",
    "calle_motivo": "alley_cause",
    "cambios": "changes",
    "choque": "collision",
    "disc_medio": "disc_mean",
    "elegido": "chosen",
    "episodios": "episodes",
    "err_alumno": "err_student",
    "err_filtro": "filter_err",
    "err_mem_medio": "err_mem_mean",
    "escala": "scale",
    "exito": "success",
    "frac_cambio": "frac_change",
    "frac_freno": "frac_brake",
    "frac_lat": "frac_latent",
    "frac_media": "frac_mean",
    "frac_otra": "frac_other",
    "frac_parado": "frac_stopped",
    "frac_perezoso": "frac_lazy",
    "frac_prudente": "frac_cautious",
    "frac_recup": "frac_recovery",
    "frac_seguidor": "frac_tracker",
    "horas": "hours",
    "jepa_pred_real": "jepa_pred_true",
    "ms_paso": "ms_step",
    "p_posible": "p_feasible",
    "pasos": "steps",
    "perdida": "loss",
    "planes": "plans",
    "pred_exito_0": "pred_success_0",
    "res_avance": "res_advance",
    "res_deriva": "res_drift",
    "res_rumbo": "res_heading",
    "success_calle": "success_row",
    "tr_choque": "tr_crash",
    "tr_nota": "tr_score",
    "v_fin": "v_end",
    "vetado": "vetoed",
    "uso_0": "use_0",
    "uso_1": "use_1",
    "uso_2": "use_2",
    "uso_3": "use_3",
    "uso_4": "use_4",
    "uso_5": "use_5",
}

# former JSON key -> current one
KEYS = {
    "abandona_imp": "abandons_infeas",
    "abandona_pos": "abandons_feas",
    "abanicos": "fans",
    "aborta": "abort",
    "ambiente": "ambient",
    "apartados": "heldout",
    "borde_angle_deg": "edge_angle_deg",
    "calle": "alley_m",
    "camara": "set_camera",
    "choca_imp": "crashes_infeas",
    "choca_imp_sin_regla": "crashes_infeas_no_rule",
    "choca_pos": "crashes_feas",
    "choca_pos_sin_regla": "crashes_feas_no_rule",
    "choque": "collision",
    "choque imaginado": "imagined",
    "choque_k": "crash_k",
    "choques_imp": "n_crashes_infeas",
    "choques_pos": "n_crashes_feas",
    "completa": "completes",
    "completa_sin_regla": "completes_no_rule",
    "curva": "curve",
    "datos": "data",
    "dif_velocidad": "diff_speed",
    "dif_volante": "diff_steering",
    "dir_sol": "sun_dir",
    "elegida": "chosen",
    "entreno": "train",
    "episodios": "episodes",
    "epoca": "epoch",
    "epocas": "epochs",
    "evita": "avoids",
    "familia": "family",
    "fisica": "physics",
    "hilera": "row_colour",
    "hilos": "threads",
    "historial": "history",
    "las dos": "both",
    "lineas": "lines",
    "lote": "batch",
    "lr_escala": "lr_scale",
    "marco": "frame",
    "mejor_validacion": "best_validation",
    "minutos": "minutes",
    "minutos_apartados": "minutes_heldout",
    "minutos_aprender": "minutes_train",
    "minutos_usados": "minutes_used",
    "mira": "target",
    "modelo": "model",
    "modo": "mode",
    "mundo": "world",
    "n_choca": "n_crash",
    "n_reglas": "n_rules",
    "no_arranca_imp": "no_start_infeas",
    "no_arranca_pos": "no_start_feas",
    "nota": "score",
    "nota persistente": "persistent",
    "opciones": "planner_options",
    "pasos": "steps",
    "perdidas": "lost",
    "perdidas_con": "lost_noise",
    "perdidas_sin": "lost_no_noise",
    "persiste": "persists",
    "pierde": "loses",
    "por_familia": "by_family",
    "presupuesto": "budget",
    "puntos": "dots",
    "referencia_campo": "field_reference",
    "registros": "logs",
    "reservada_level": "held_out_level",
    "resumen": "summary",
    "segundos": "seconds",
    "semilla": "seed",
    "success_calle_ci95_feasible": "success_alley_ci95_feasible",
    "success_calle_rate_feasible": "success_alley_rate_feasible",
    "tabla": "table",
    "terreno_familia": "terrain_family",
    "terreno_level": "terrain_level",
    "trazas": "traces",
    "validacion": "validation",
    "variante": "variant",
    "vehiculos": "vehicles",
    "para": "stops",
}

# former JSON string value -> current one
VALUES = {
    "barro": "mud",
    "bicicleta": "bicycle",
    "campo": "field",
    "cenital": "top_view",
    "choque imaginado": "imagined",
    "ladera": "hillside",
    "las dos": "both",
    "nota": "score",
    "nota persistente": "persistent",
}


def rename_name(name: str) -> str:
    return NAMES.get(name, name)


def translate_json(o):
    if isinstance(o, dict):
        return {KEYS.get(k, k): translate_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [translate_json(v) for v in o]
    if isinstance(o, str):
        return VALUES.get(o, o)
    return o


def fix_csv(p: Path, apply: bool) -> bool:
    raw = p.read_text(encoding="utf-8")
    first, sep, rest = raw.partition("\n")
    header = next(csv.reader([first.rstrip("\r")]))
    new = [COLUMNS.get(c, c) for c in header]
    if new == header:
        return False
    if apply:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="").writerow(new)
        eol = "\r" if first.endswith("\r") else ""
        p.write_text(buf.getvalue() + eol + sep + rest, encoding="utf-8", newline="")
    return True


def fix_json(p: Path, apply: bool) -> bool:
    raw = p.read_text(encoding="utf-8")
    try:
        d = json.loads(raw)
    except ValueError:
        return False
    e = translate_json(d)
    if e == d:
        return False
    if apply:
        indent = 1 if raw.startswith("{\n ") and not raw.startswith("{\n  ") else (2 if raw.startswith("{\n") else None)
        p.write_text(json.dumps(e, indent=indent, ensure_ascii=False) + ("\n" if raw.endswith("\n") else ""),
                     encoding="utf-8", newline="")
    return True


def migrate(root: Path, apply: bool) -> None:
    n_csv = n_json = 0
    for d, _, files in os.walk(root):
        for f in files:
            p = Path(d) / f
            if f.endswith(".csv"):
                n_csv += fix_csv(p, apply)
            elif f.endswith(".json") and f != "legacy_migration.json" and p.stat().st_size < 50e6:
                n_json += fix_json(p, apply)
    moves = []
    for d, dirs, files in os.walk(root, topdown=False):  # deepest first, so parents are renamed last
        for f in files + dirs:
            new = rename_name(f)
            if new != f:
                a, b = Path(d) / f, Path(d) / new
                if b.exists():
                    print(f"skipped, target exists: {b}")
                    continue
                moves.append([str(a.relative_to(root)), str(b.relative_to(root))])
                if apply:
                    a.rename(b)
    print(f"{n_csv} CSV headers, {n_json} JSON files and {len(moves)} names "
          + ("changed" if apply else "would change (run with --apply)"))
    if apply:
        log = root / "legacy_migration.json"
        old = json.loads(log.read_text(encoding="utf-8")) if log.exists() else []
        log.write_text(json.dumps(old + moves, indent=1), encoding="utf-8")


def undo(root: Path) -> None:
    log = root / "legacy_migration.json"
    moves = json.loads(log.read_text(encoding="utf-8"))
    for a, b in reversed(moves):
        if (root / b).exists():
            (root / b).rename(root / a)
    print(f"{len(moves)} names restored; CSV headers and JSON keys keep their English names")
    log.unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root", nargs="?", default="runs")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--undo", action="store_true", help="restores the folder and file names of an earlier --apply")
    a = ap.parse_args()
    undo(Path(a.root)) if a.undo else migrate(Path(a.root), a.apply)
