#!/bin/bash
set -eu
u=$("$P" -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))')
g++ -O3 -ffp-contract=off -std=c++17 -shared -fPIC -I"$u/include" monitor.cpp "$u/libmujoco.so.3.8.1" -o monitor.so
