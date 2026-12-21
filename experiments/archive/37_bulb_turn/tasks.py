"""Experiment 37: teach TurnWM to make a bulb turn. Writes cluster/tasks/lat37_*.txt, one command per line.

  python experiments/archive/37_bulb_turn/tasks.py

Order on CESGA:
  1. library: sbatch --time=06:00:00 --export=ALL,MODE=joint,N=2000,SEED=23,LANES=6,MARGIN=6,BULB=always,NAME=joint_c6_bulb_v1 cluster/library.sbatch
     and at the same time lat37_exams.txt (1 line: derives dev_set_v2 with the walls at 6 m and annotates it)
  2. lat37_train.txt (3 lines, one per seed), when the library finishes
  3. lat37_exam.txt, when the training runs finish
  4. python experiments/archive/37_bulb_turn/analyse.py

Third version (bc10_r: many more bulb turns in training), files lat37c_*:
  1. lat37c_test.txt (short test)
  2. lat37c_library.txt (1 line: bulb-turn-only library and union with joint_c6_bulb_v1)
  3. lat37c_train.txt (3 lines) and lat37c_exam.txt (2 lines), chained
  4. python experiments/archive/37_bulb_turn/analyse.py --version c
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = "$UVRUN python"
EXP = "experiments/archive/37_bulb_turn"
DEV, P6 = "data/eval/dev_set_v2.json", "data/eval/dev_set_v2_walls6.json"
OUT = "runs/bulb37"
LAT31 = "+".join(f"runs/latent31/seed_{s}/model.pt" for s in range(3))
LAT37 = "+".join(f"runs/latent37/seed_{s}/model.pt" for s in range(3))
RULE = "plan=0:im=10:pick=min:veto=-12:abort=-42:collision=2:crash_k=2:trace=1"  # TurnWM's (experiment 33)
SYSTEMS = {"ss10_r": f"lat=ss10_r@{LAT31}:{RULE}",   # TurnWM, as is
            "bb10_r": f"lat=bb10_r@{LAT37}:{RULE}"}   # the same, trained with walls at 6 m, bulb turns and gear change at -6
CONDS = "mj1 base"  # MuJoCo field and our own simulator, without perturbations


def exam(ev: str, root: str, conds: str, model: str) -> str:
    return f'EVAL={ev} ROOT={root} bash experiments/11_robustness/exam.sh $W "{conds}" "{model}"'


def train_latent(root: str, seed: int, hours: float, cfg: str = "configs/train_lat_mj_c6bulb.yaml") -> str:
    return (f"{PY} experiments/21_latent/train_latent.py --round 2 --config {cfg} --mu real "
            f"--mem 32 --root {root} --seed {seed} --hours {hours} --cores $W")


def write_tasks(name: str, lines: list[str]) -> None:
    p = ROOT / "cluster/tasks" / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"{p.relative_to(ROOT)}: {len(lines)} lines (--array=0-{len(lines) - 1})")


def main() -> None:
    write_tasks("lat37_exams.txt", [
        f"{PY} scripts/derive_exam.py --base {DEV} --x-margin 6 --relabel --workers $W --out {P6} && "
        f"{PY} {EXP}/annotate.py --exam {P6} --workers $W"])
    write_tasks("lat37_train.txt", [train_latent("runs/latent37", s, 5.3) for s in range(3)])
    lines = [exam(P6, OUT, CONDS, m) for m in SYSTEMS.values()]
    lines += [exam(DEV, OUT, CONDS, m) for m in SYSTEMS.values()]  # walls at 2 m: for information only
    write_tasks("lat37_exam.txt", lines)
    # functional test: library of 30 candidates, 20 derived and annotated scenarios, 12 minutes of
    # training and exam of the test model on those 20
    P = "runs/test37"
    mini, mini6 = f"{P}/mini.json", f"{P}/mini6.json"
    subset_cmd = (f"{PY} -c \"import json; d=json.load(open('{DEV}', encoding='utf-8')); d['scenarios']=d['scenarios'][:20]; "
           f"json.dump(d, open('{mini}', 'w', encoding='utf-8'))\"")
    cfg = f"{P}/cfg.yaml"
    steps = [f"rm -rf {P} && mkdir -p {P}",
             f"{PY} scripts/build_scenario_library.py --mode joint --n 30 --seed 37 --lanes-max 6 --x-margin 6 "
             f"--bulb always --workers $W --out {P}/lib.npz",
             f"sed 's#data/libraries/joint_c6_bulb_v1.npz#{P}/lib.npz#' configs/train_lat_mj_c6bulb.yaml > {cfg}",
             subset_cmd,
             f"{PY} scripts/derive_exam.py --base {mini} --x-margin 6 --relabel --workers $W --out {mini6}",
             f"{PY} {EXP}/annotate.py --exam {mini6} --workers $W",
             train_latent(P, 0, 0.2).replace("configs/train_lat_mj_c6bulb.yaml", cfg),
             exam(mini6, f"{P}/ex", "mj1", f"lat=p37@{P}/seed_0/model.pt:{RULE}"),
             f"test -f {P}/ex/p37/mj1/exam_mini6/episodes.csv && echo TEST_OK"]
    write_tasks("lat37_test.txt", [" && ".join(steps)])
    third_version()


def bulb_library_cmd(n: int, seed: int, out: str) -> str:
    return (f"{PY} scripts/build_scenario_library.py --mode joint --n {n} --seed {seed} --lanes-max 6 --x-margin 6 "
            f"--bulb always --bulb-only --workers $W --out {out}")


def third_version() -> None:
    """Third version: the second one's library plus a bulb-turn-only library (4 000 vineyards where it can fit)."""
    cfg = "configs/train_lat_mj_c6c.yaml"
    write_tasks("lat37c_library.txt", [
        bulb_library_cmd(4000, 3737, "data/libraries/bulb_solo_v1.npz") + " && "
        f"{PY} scripts/build_scenario_library.py --merge data/libraries/joint_c6_bulb_v1.npz "
        "data/libraries/bulb_solo_v1.npz --out data/libraries/joint_c6_bulb_v2.npz"])
    write_tasks("lat37c_train.txt", [train_latent("runs/latent37c", s, 5.3, cfg) for s in range(3)])
    lat = "+".join(f"runs/latent37c/seed_{s}/model.pt" for s in range(3))
    m = f"lat=bc10_r@{lat}:{RULE}"
    write_tasks("lat37c_exam.txt", [exam(P6, OUT, CONDS, m), exam(DEV, OUT, CONDS, m)])
    P = "runs/test37c"
    steps = [f"rm -rf {P} && mkdir -p {P}", bulb_library_cmd(40, 37, f"{P}/lib.npz"),
             f"{PY} -c \"import numpy as np, json; d=np.load('{P}/lib.npz'); m=json.loads(str(d['meta'])); "
             f"print('TEST_OK' if m['n_kept'] > 0 and m['n_kept'] == m['n_bulb'] else 'TEST_BAD', m)\""]
    write_tasks("lat37c_test.txt", [" && ".join(steps)])


if __name__ == "__main__":
    main()
