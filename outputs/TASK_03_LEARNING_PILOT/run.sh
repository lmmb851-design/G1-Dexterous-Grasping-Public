#!/bin/bash
set -eu
cd "$(dirname "$0")"
export P="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
export MPLCONFIGDIR=$(mktemp -d)
src=$PWD
t1=$(realpath ../TASK_01_FEASIBILITY)
t2=$(realpath ../TASK_02_PHYSICS)
(cd "$t2";sha256sum --quiet -c SHA256SUMS)
(cd "$t1";sha256sum --quiet -c "$t2/evidence/TASK01.sha256")
for f in selection.sha256 archive.sha256 sampling.sha256;do sha256sum --quiet -c "$f";done
sha256sum --quiet -c locked.sha256
case "${1:-check}" in
 check)
  sha256sum --quiet -c SHA256SUMS
  "$P" check.py
  exit ;;
 derive|reproduce)
  mkdir -p ../../work
  root=$(realpath "$(mktemp -d ../../work/pilot-XXXXXXXX)")
  ln -s "$t1" "$root/TASK_01_FEASIBILITY"
  ln -s "$t2" "$root/TASK_02_PHYSICS"
  mkdir -p "$root/branch"/{FIGURES,TABLES,CANDIDATE_DATASET,runs}
  cp ./*.py ./*.md ./*.sha256 ./*.sh ./*.xml ./*.json CASES.csv CANDIDATES.csv monitor.cpp requirements.txt "$root/branch/"
  cd "$root/branch";echo "$PWD"
  ln -s ../TASK_02_PHYSICS/assets assets ;;
 *) exit 2 ;;
esac
bash build.sh
"$P" split.py
sha256sum --quiet -c selection.sha256
"$P" review.py
if [ "$1" = reproduce ];then
 "$P" experiment.py F0 debug
 "$P" experiment.py F1 debug
 "$P" experiment.py F0 test
 "$P" experiment.py F1 all
 "$P" camera.py
 bash launch.sh
 "$P" generate.py rest
 "$P" numerical.py
 "$P" archive.py
else
 cp -r "$src"/runs/. runs/
 cp "$src"/TABLES/{cameras.csv,full_*.npz} TABLES/
 cp "$src"/CANDIDATE_DATASET/{obs_*.npz,audit_only.csv,candidates.csv} CANDIDATE_DATASET/
 "$P" validate_physics.py
 "$P" pilot.py
fi
"$P" geometry.py
"$P" curves.py
"$P" check_inputs.py
"$P" dataset.py
"$P" sensitivity.py
"$P" failure_table.py
if "$P" -c 'import json,sys;sys.exit(not json.load(open("TABLES/ml_gate.json"))["passed"])';then
 "$P" learning.py
 "$P" rank_check.py
"$P" macro.py
"$P" ablation.py
fi
"$P" charts.py
"$P" check.py
