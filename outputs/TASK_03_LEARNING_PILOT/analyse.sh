#!/bin/bash
set -eu
"$P" dataset.py
"$P" sensitivity.py
"$P" failure_table.py
"$P" learning.py
"$P" rank_check.py
"$P" macro.py
"$P" ablation.py
"$P" charts.py
"$P" summary_check.py
