"""Experiment 36: final exam on eval_set_v12. Writes cluster/tasks/lat36_*.txt, one command per line.

  python experiments/36_final_exam/tasks.py
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V12, DEV = "data/eval/eval_set_v12.json", "data/eval/dev_set_v2.json"
OUT = "runs/final36"
PY = "$UVRUN python"
# conditions, by group
GROUPS = {"own": "base sensors held_out both", "field": "mj1 mj2 mj1s", "new": "mjr mjb mjl mjlr"}
LAT31 = "+".join(f"runs/latent31/seed_{s}/model.pt" for s in range(3))
LAT25 = "+".join(f"runs/latent25/seed_{s}/model.pt" for s in range(3))
NO_RULE = f"{LAT31}:plan=0:im=10:pick=min"
# system: what exam.sh understands
SYSTEMS = {
    "classical": "classical",                                    # Hybrid A* and tracker, nothing learned
    "fpert": "fpert",                                        # a single learned policy (F_pert student)
    "round8": "round8",                                      # planner with policies and filter (adopted)
    "cp10_v4a": f"lat=cp10_v4a@{LAT25}:plan=0:mu=filter:im=10:pick=min:veto=4:abort=-10",  # experiment 27
    "ss10_r": f"lat=ss10_r@{NO_RULE}:veto=-12:abort=-42:collision=2:crash_k=2:trace=1",          # experiments 31 and 33
    "nostop_ss10": f"lat=nostop_ss10@{NO_RULE}",                         # the same without stopping rule
}
SLOW = ("round8", "classical")  # one line per condition (the classical one takes several minutes per scenario in MuJoCo)


def exam(ev: str, root: str, conds: str, model: str) -> str:
    return f'EVAL={ev} ROOT={root} bash experiments/11_robustness/exam.sh $W "{conds}" "{model}"'


def write_tasks(name: str, lines: list[str]) -> None:
    p = ROOT / "cluster/tasks" / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(ROOT)}: {len(lines)} lines (--array=0-{len(lines) - 1})")


def main() -> None:
    lines = []
    for s, m in SYSTEMS.items():
        for g, conds in GROUPS.items():
            if s in SLOW:
                lines += [exam(V12, OUT, c, m) for c in conds.split()]
            else:
                lines.append(exam(V12, OUT, conds, m))
    write_tasks("lat36_final.txt", lines)
    # functional test: 20 scenarios from dev_set_v2 (not from eval_set_v12), one condition from each group
    P, mini = "runs/test36", "runs/test36/mini.json"
    subset_cmd = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
           f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
    steps = [f"rm -rf {P} && mkdir -p {P}", subset_cmd,
             exam(mini, P, "both mj1s mjlr", " ".join(SYSTEMS.values())),
             f"ls {P}/*/*/exam_mini/summary.json | wc -l",
             f"test $(ls {P}/*/*/exam_mini/summary.json | wc -l) -eq {3 * len(SYSTEMS)} && echo TEST_OK"]
    write_tasks("lat36_test.txt", [" && ".join(steps)])


if __name__ == "__main__":
    main()
