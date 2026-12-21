"""Writes the task files of experiment 34 (cluster/tasks/lat34_*.txt), one command per line.

  python experiments/34_latent_new_physics/tasks.py                 # functional test and step A
  python experiments/34_latent_new_physics/tasks.py --physics mjb    # step B, with the physics that comes out of step A
  python experiments/34_latent_new_physics/tasks.py --physics mjb --candidate m30   # confirmation
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "experiments/34_latent_new_physics"
RULE = "plan=0:im=10:pick=min:veto=-12:abort=-42:collision=2:crash_k=2:trace=1"  # the one from experiment 33
PHYSICS = ("mjr", "mjb", "mjl")
VARIANTS = [f"{v}{m}" for v in ("m", "t") for m in (10, 30, 180)]
DEV, V12 = "data/eval/dev_set_v2.json", "data/eval/eval_set_v12.json"
PY = "$UVRUN python"


def models(folder: str) -> str:
    return "+".join(f"{folder}/seed_{s}/model.pt" for s in range(3))


SS = f"{models('runs/latent31')}:{RULE}"
CP = f"{models('runs/latent25')}:plan=0:mu=filter:im=10:pick=min:veto=4:abort=-10"


def exam(ev: str, root: str, conds: str, model: str) -> str:
    return f'EVAL={ev} ROOT={root} bash experiments/11_robustness/exam.sh $W "{conds}" "{model}"'


def references(ev: str, conds: list[str]) -> list[str]:
    """ss10_r and cp10_v4a in all conditions (one line each) and round8 in one line per condition."""
    return ([exam(ev, "runs/ensemble33", " ".join(conds), f"lat=ss10_r@{SS}"),
             exam(ev, "runs/ensemble27", " ".join(conds), f"lat=cp10_v4a@{CP}")]
            + [exam(ev, "runs/physics20", c, "round8") for c in conds])


def write_tasks(name: str, lines: list[str]) -> None:
    p = ROOT / "cluster/tasks" / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(ROOT)}: {len(lines)} lines (--array=0-{len(lines) - 1})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", choices=PHYSICS, default=None)
    ap.add_argument("--candidate", choices=VARIANTS, default=None)
    args = ap.parse_args()

    if args.physics is None:
        # step A: the three unseen physics (without and with noise) and our own simulator (base and both)
        conds = [f + s for f in PHYSICS for s in ("", "s")] + ["base", "both"]
        write_tasks("lat34_fisicas.txt", references(DEV, conds))
        # functional test, in runs/test34: nothing it measures counts as a result (20 scenarios)
        P, mini = "runs/test34", "runs/test34/mini.json"
        subset_cmd = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
               f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
        reaj = lambda v: (f"{PY} {EXP}/finetune.py --model runs/latent31/seed_0/model.pt --logs {P}/reg "  # noqa: E731
                          f"--sim {P}/sim --minutes 3 --variant {v} --max-updates 60 --every 20 --out {P}/{v}/seed_0")
        steps = [
            f"{PY} -m pytest tests/test_unseen_physics.py tests/test_stop_rule.py -q",
            f"{PY} -m pytest tests/test_latent.py -q",
            f"rm -rf {P} && mkdir -p {P}",
            # the new code does not change what came before: ss10_r on mj1 ends the same as in experiment 33
            exam(DEV, P, "mj1", f"lat=ss10_r@{SS}"),
            f"{PY} experiments/33_latent_stop/choose.py --equal {P}/ss10_r/mj1/exam_dev_set_v2 "
            "runs/ensemble33/ss10_r/mj1/exam_dev_set_v2",
            subset_cmd,
            exam(mini, P, "mjr mjb mjl mjrs mjbs mjls base both", f"lat=ss10_r@{SS}"),
            f"ls {P}/ss10_r/{{mjr,mjb,mjl,mjrs,mjbs,mjls,base,both}}/exam_mini/summary.json > /dev/null",
            f'{PY} {EXP}/record.py --config configs/logs_mjb.yaml --model "{SS}" --minutes 4 --processes 4 --out {P}/reg',
            f'{PY} {EXP}/record.py --config configs/logs_mjr.yaml --model "{SS}" --minutes 2 --processes 4 --out {P}/reg_r',
            f'{PY} {EXP}/record.py --config configs/logs_mjl.yaml --model "{SS}" --minutes 2 --processes 4 --out {P}/reg_l',
            f'{PY} {EXP}/record.py --config configs/train_lat_mj_c6s.yaml --model "{SS}" --minutes 8 --processes 4 --out {P}/sim',
            reaj("m"), reaj("t"),
            exam(mini, P, "mjb", f"lat=pr_m@{P}/m/seed_0/model.pt:plan=0"),
            exam(mini, P, "mjb", f"lat=pr_t@{P}/t/seed_0/model.pt:plan=0"),
            f"ls {P}/pr_m/mjb/exam_mini/summary.json {P}/pr_t/mjb/exam_mini/summary.json > /dev/null",
            # the ceiling: resume the training of experiment 31 in the new physics, for a few minutes
            f"mkdir -p {P}/ceiling/seed_0 && cp runs/latent31/seed_0/checkpoint.pt {P}/ceiling/seed_0/checkpoint.pt",
            f"{PY} experiments/21_latent/train_latent.py --round 2 --config configs/train_lat_mj_c6s_mjb.yaml --mu real "
            f"--mem 32 --demo 0 --root {P}/ceiling --seed 0 --hours 0.1 --cores $W",
            f"tail -3 {P}/ceiling/seed_0/progress.csv; ls {P}/ceiling/seed_0/model.pt && rm -rf {P}/ceiling/seed_0/data",
        ]
        write_tasks("lat34_prueba.txt", [" && ".join(steps)])
        return

    F, L = args.physics, f"runs/latent34/{args.physics}"
    conds = f"{F} {F}s mj1 mj2 mj1s"
    if args.candidate is None:
        write_tasks("lat34_registros.txt", [
            f'{PY} {EXP}/record.py --config configs/reg_{F}.yaml --model "{SS}" --minutes 180 --processes $W '
            f"--out {L}/logs",
            f'{PY} {EXP}/record.py --config configs/train_lat_mj_c6s.yaml --model "{SS}" --minutes 360 --processes $W '
            f"--seed 1 --out runs/latent34/sim"])
        write_tasks("lat34_reajuste.txt", [
            "(for S in 0 1 2; do " + f"{PY} {EXP}/finetune.py --model runs/latent31/seed_$S/model.pt "
            f"--logs {L}/logs --sim runs/latent34/sim --minutes {v[1:]} --variant {v[0]} --seed $S "
            f"--out {L}/{v}/seed_$S & done; wait) && ls {L}/{v}/seed_0/model.pt {L}/{v}/seed_1/model.pt "
            f"{L}/{v}/seed_2/model.pt > /dev/null" for v in VARIANTS])
        write_tasks("lat34_techo.txt", [
            f"mkdir -p {L}/ceiling/seed_{s} && cp -n runs/latent31/seed_{s}/checkpoint.pt {L}/ceiling/seed_{s}/checkpoint.pt && "
            f"{PY} experiments/21_latent/train_latent.py --round 2 --config configs/train_lat_mj_c6s_{F}.yaml --mu real "
            f"--mem 32 --demo 0 --root {L}/ceiling --seed {s} --hours 1.5 --cores $W" for s in range(3)])
        write_tasks("lat34_dev.txt", [exam(DEV, "runs/ensemble34", conds, f"lat=ra_{v}@{models(f'{L}/{v}')}:{RULE}")
                                   for v in VARIANTS + ["ceiling"]])
        write_tasks("lat34_v12.txt", [f"{PY} scripts/build_eval_set.py --n 240 --n-edge 200 --n-nominal 40 --seed 2039 "
                                   f"--mirror-frac 0.5 --workers $W --out {V12}"])
        return
    v = args.candidate
    write_tasks("lat34_conf.txt", [exam(V12, "runs/ensemble34", conds, f"lat=ra_{x}@{models(f'{L}/{x}')}:{RULE}")
                                for x in (v, "ceiling")] + references(V12, conds.split()))


if __name__ == "__main__":
    main()
