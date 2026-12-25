#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export P="${PYTHON:-python3}"
export MPLCONFIGDIR=$(mktemp -d)
source_dir=$PWD
parent=$(realpath ../TASK_01_FEASIBILITY)
sha256sum -c evidence/frozen.sha256 --quiet
(cd "$parent"; sha256sum --quiet -c "$source_dir/evidence/TASK01.sha256")
case "${1:-check}" in
 check)
   sha256sum --quiet -c SHA256SUMS
   "$P" validate.py ;;
 derive|reproduce)
   mkdir -p ../../work
   target=$(realpath "$(mktemp -d ../../work/physics-XXXXXXXX)")
   echo "$target/branch"
   ln -s "$parent" "$target/TASK_01_FEASIBILITY"
   mkdir -p "$target/branch"/{FIGURES,TABLES,evidence,runs}
   cp -r ./*.py ./*.md ./*.json ./*.xml monitor.cpp build.sh run.sh requirements.txt assets CASES.csv CANDIDATES.csv "$target/branch/"
   cp evidence/*.sha256 "$target/branch/evidence/"
   cd "$target/branch"
   sha256sum -c evidence/frozen.sha256 --quiet
   bash build.sh
   if [[ "$1" == reproduce ]]; then
     "$P" audit.py
     "$P" experiment.py paired
     "$P" gate.py
     "$P" experiment.py original
     "$P" convergence.py
     "$P" experiment.py direction
   else
     cp -r "$source_dir"/runs/. runs/
     cp "$source_dir"/TABLES/{solver_checks,geoms,joints,effective_contacts,geometry_difference}.csv TABLES/
     cp "$source_dir"/evidence/{solver_*.npz,couplings.json,options.txt} evidence/
     "$P" gate.py
   fi
   "$P" paired_stats.py
   "$P" original_stats.py
   "$P" explain.py > evidence/phase_summary.txt
   "$P" witness.py
   "$P" directions.py
   "$P" storage.py
   "$P" plots.py paired contact direction
   "$P" validate.py ;;
 *) echo 'bash run.sh [check|derive|reproduce]';exit 2 ;;
esac
