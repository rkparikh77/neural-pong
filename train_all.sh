#!/bin/sh
# Trains the three variants compared in the README (about 30 minutes on an M-series Mac).
set -e
PY=${PYTHON:-python}
mkdir -p ckpt
$PY train.py --mode teacher --steps 5000 --out ckpt/teacher.pt
$PY train.py --mode noise --steps 5000 --out ckpt/noise.pt
$PY train.py --mode selfforce --steps 1500 --bs 64 --unroll 6 --lr 3e-4 --init ckpt/teacher.pt --out ckpt/selfforce.pt
