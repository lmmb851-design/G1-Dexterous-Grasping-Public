#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
P="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=$(mktemp -d)
old=$(realpath ../TASK_03_LEARNING_PILOT)
(cd "$old";sha256sum --quiet -c SHA256SUMS)
(cd ../TASK_02_PHYSICS;sha256sum --quiet -c SHA256SUMS)
(cd ../TASK_01_FEASIBILITY;sha256sum --quiet -c ../TASK_02_PHYSICS/evidence/TASK01.sha256)
sha256sum --quiet -c design.sha256
sha256sum --quiet -c selection.sha256
case "${1:-check}" in
 check)
  sha256sum --quiet -c SHA256SUMS
  "$P" check.py
  exit 0 ;;
 reproduce)
  here=$PWD
  mkdir -p ../../work
  dist=$(realpath "$(mktemp -d ../../work/robustness-XXXXXXXX)")
  ln -s "$old" "$dist/TASK_03_LEARNING_PILOT"
  mkdir -p "$dist"/run/{FIGURES,TABLES}
  cp -r ./*.py source ./*.md ./*.sh requirements.txt "$dist/run/"
  cd "$dist/run";echo "$PWD" ;;
 *) exit 2 ;;
esac
"$P" audit.py
"$P" plan_pool.py
"$P" design.py
sha256sum --quiet -c "$here/design.sha256"
"$P" select_models.py
sha256sum TOP1_SELECTION.csv TABLES/alternatives.csv TABLES/scores.csv TABLES/training.csv TABLES/fits.json >selection.sha256
"$P" evaluate.py
"$P" detail.py
"$P" mechanism.py
"$P" figures.py
"$P" check.py
for f in DATA_SPLIT.csv BASELINE_REPRODUCTION.csv ROBUSTNESS_BY_OBJECT.csv ROBUSTNESS_BY_ERROR.csv SELECTION_DIFFERENCE.csv TABLES/variants.csv TABLES/scores.csv;do cmp "$f" "$here/$f";done
echo 'Exact CSV checks passed'
