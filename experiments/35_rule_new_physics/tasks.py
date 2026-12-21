"""Writes the task files of experiment 35 (cluster/tasks/lat35_*.txt), one command per line.

  python experiments/35_rule_new_physics/tasks.py                  # test, traces, calibration and references
  python experiments/35_rule_new_physics/tasks.py --exams       # called by the calibration on CESGA: the
                                                                      # exams with the rules that came out
  python experiments/35_rule_new_physics/tasks.py --candidate r1_30   # confirmation on eval_set_v12
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "experiments/35_rule_new_physics"
RECORD_SCRIPT = "experiments/34_latent_new_physics/record.py"
DEV, V12 = "data/eval/dev_set_v2.json", "data/eval/eval_set_v12.json"
PY = "$UVRUN python"
# physics being calibrated: (configuration of the traces, exam conditions)
PHYSICS = {"field": ("logs_field", "mj1 mj2 mj1s"), "mjl": ("logs_mjl", "mjl mjls"), "mjlr": ("logs_mjlr", "mjlr mjlrs"),
           "mjb": ("logs_mjb", "mjb mjbs"), "mjr": ("logs_mjr", "mjr mjrs")}
VARIANTS = ["r1_30", "r1_180", "r2_30", "r2_180"]
TRACES, RULES, ROOT35 = "runs/latent35/traces", "runs/latent35/rules", "runs/ensemble35"
MODELS = "+".join(f"runs/latent31/seed_{s}/model.pt" for s in range(3))
NO_RULE = f"{MODELS}:plan=0:im=10:pick=min"  # without stopping rule
SS = f"{NO_RULE}:veto=-12:abort=-42:collision=2:crash_k=2:trace=1"  # ss10_r, the one from experiment 33
CP = ("+".join(f"runs/latent25/seed_{s}/model.pt" for s in range(3))
      + ":plan=0:mu=filter:im=10:pick=min:veto=4:abort=-10")


def exam(ev: str, root: str, conds: str, model: str) -> str:
    return f'EVAL={ev} ROOT={root} bash experiments/11_robustness/exam.sh $W "{conds}" "{model}"'


def write_tasks(name: str, lines: list[str]) -> None:
    p = ROOT / "cluster/tasks" / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(ROOT)}: {len(lines)} lines (--array=0-{len(lines) - 1})")


def rule_spec(rules: str, variant: str, phys: str) -> str:
    return json.loads((ROOT / rules / f"{variant}_{phys}.json").read_text(encoding="utf-8"))["spec"]


def calibrate(traces: str, rules: str, variant: str, phys: str) -> str:
    mode, minutes = variant.split("_")
    return (f"{PY} {EXP}/calibrate.py --traces {traces}/{phys} --field {traces}/field --minutes {minutes} "
            f"--mode {mode} --out {rules}/{variant}_{phys}.json")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exams", action="store_true")
    ap.add_argument("--candidate", choices=VARIANTS, default=None)
    ap.add_argument("--rules", default=RULES)
    ap.add_argument("--eval", default=DEV)
    ap.add_argument("--root", default=ROOT35)
    ap.add_argument("--physics-list", default=" ".join(PHYSICS), help="only for the functional test")
    ap.add_argument("--out", default="lat35_examenes.txt")
    args = ap.parse_args()
    physics_list = args.physics_list.split()

    if args.exams:  # one line per (variant, physics): the rule calibrated in that physics, in its conditions
        write_tasks(args.out, [exam(args.eval, args.root, PHYSICS[f][1],
                                   f"lat=c35_{v}@{MODELS}:{rule_spec(args.rules, v, f)}:trace=1")
                            for v in VARIANTS for f in physics_list])
        return

    if args.candidate:  # confirmation: slope, the held-out one and field, with the rules calibrated in dev
        v = args.candidate
        conds = "mjl mjls mjlr mjlrs mj1 mj2 mj1s"
        write_tasks("lat35_conf.txt",
                 [exam(V12, ROOT35, PHYSICS[f][1], f"lat=c35_{v}@{MODELS}:{rule_spec(RULES, v, f)}:trace=1")
                  for f in ("mjl", "mjlr", "field")]
                 + [exam(V12, "runs/ensemble33", conds, f"lat=ss10_r@{SS}"),
                    exam(V12, "runs/ensemble34", conds, f"lat=nostop_ss10@{NO_RULE}"),
                    exam(V12, "runs/ensemble27", conds, f"lat=cp10_v4a@{CP}")]
                 + [exam(V12, "runs/physics20", c, "round8") for c in conds.split()])
        return

    # traces without stopping rule (180 minutes per physics), on library scenarios
    write_tasks("lat35_trazas.txt", [f'{PY} {RECORD_SCRIPT} --config configs/{PHYSICS[f][0]}.yaml --model "{NO_RULE}:trace=1" '
                                  f"--minutes 180 --processes $W --seed 35 --out {TRACES}/{f}" for f in PHYSICS])
    # calibrate the 20 rules and write the exams (launched by the next job)
    write_tasks("lat35_calibra.txt", [" && ".join([calibrate(TRACES, RULES, v, f) for v in VARIANTS for f in PHYSICS]
                                               + [f"$UVRUN python {EXP}/tasks.py --exams"])])
    # references where nothing has been examined: the held-out physics; and without rule in all
    write_tasks("lat35_refs.txt", [
        exam(DEV, "runs/ensemble33", "mjlr mjlrs", f"lat=ss10_r@{SS}"),
        exam(DEV, "runs/ensemble27", "mjlr mjlrs", f"lat=cp10_v4a@{CP}"),
        exam(DEV, "runs/ensemble34", "mj1 mj2 mj1s mjlr mjlrs mjb mjbs mjr mjrs", f"lat=nostop_ss10@{NO_RULE}"),
        exam(DEV, "runs/physics20", "mjlr", "round8"),
        exam(DEV, "runs/physics20", "mjlrs", "round8")])
    # functional test, in runs/test35 (20 scenarios, a few minutes): nothing it measures is a result
    P, mini = "runs/test35", "runs/test35/mini.json"
    subset_cmd = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
           f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
    steps = [f"{PY} -m pytest tests/test_stop_rule_new_physics.py tests/test_unseen_physics.py tests/test_stop_rule.py -q",
             f"rm -rf {P} && mkdir -p {P}", subset_cmd]
    steps += [f'{PY} {RECORD_SCRIPT} --config configs/{PHYSICS[f][0]}.yaml --model "{NO_RULE}:trace=1" --minutes 6 --processes 4 '
              f"--seed 35 --out {P}/traces/{f}" for f in ("field", "mjl")]
    steps += [f"ls {P}/traces/field/trazas_00.jsonl {P}/traces/mjl/trazas_03.jsonl > /dev/null"]
    steps += [calibrate(f"{P}/traces", f"{P}/rules", v, f).replace("--minutes 30", "--minutes 3")
              for v in VARIANTS for f in ("field", "mjl")]
    steps += [f"$UVRUN python {EXP}/tasks.py --exams --rules {P}/rules --eval {mini} --root {P} "
              f"--physics-list mjl --out lat35_prueba_ex.txt",
              "head -1 cluster/tasks/lat35_prueba_ex.txt | cut -c1-200",
              "eval \"$(head -1 cluster/tasks/lat35_prueba_ex.txt)\"",
              f"ls {P}/c35_r1_30/mjl/exam_mini/summary.json {P}/c35_r1_30/mjls/exam_mini/summary.json > /dev/null",
              exam(mini, P, "mjlr", f"lat=ss10_r@{SS}"),
              f"ls {P}/ss10_r/mjlr/exam_mini/summary.json > /dev/null && echo TEST_OK"]
    write_tasks("lat35_prueba.txt", [" && ".join(steps)])


if __name__ == "__main__":
    main()
