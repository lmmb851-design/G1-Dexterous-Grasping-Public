#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
P="${PYTHON:-python3}"
export MPLCONFIGDIR="$(mktemp -d)"
case "${1:-check}" in
 check) sha256sum --quiet -c SHA256SUMS; "$P" historical.py; "$P" check.py ;;
 reproduce|pilot)
   source_dir="$PWD"
   mkdir -p ../../work
   target=$(mktemp -d ../../work/day1-XXXXXXXX)
   echo "$target"
   cp -r *.py assets template.xml hand.json requirements.txt "$target/"
   cd "$target"
   mkdir DATASET FIGURES VIDEOS
   cp "$source_dir"/DATASET/0*.npz DATASET/
   "$P" world.py
   "$P" oracle.py
   "$P" batch_day1.py pilot
   if [[ "$1" == pilot ]]; then exit 0; fi
   "$P" batch_day1.py resume
   "$P" verify.py
   "$P" analysis_day1.py
   "$P" figures.py
   "$P" sensitivity.py
   "$P" media.py gallery
   "$P" media.py candidates
   "$P" media.py movies ;;
 *) echo "Usage: bash run.sh [check|pilot|reproduce]"; exit 2 ;;
esac
