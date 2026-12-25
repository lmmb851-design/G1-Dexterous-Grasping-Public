#!/bin/bash
set -eu
sha256sum -c archive.sha256
sha256sum -c selection.sha256
"$P" validate_physics.py
df -h .
"$P" generate.py first
"$P" pilot.py
