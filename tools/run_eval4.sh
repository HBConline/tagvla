#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY=.venv/Scripts/python
BASE=D:/tagvla_ckpts/baseline/pretrained_model
FULL=C:/tagvla_ckpts/full/pretrained_model

echo "=== R1 baseline $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --no-pose --ckpt "$BASE" --seed 0 --out outputs/eval_r1 2>&1 | tee outputs/eval_r1_baseline.log | tail -8

echo "=== R1 full $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --ckpt "$FULL" --seed 0 --out outputs/eval_r1 2>&1 | tee outputs/eval_r1_full.log | tail -8

echo "=== R2 baseline $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --no-pose --ckpt "$BASE" --seed 1000 --out outputs/eval_r2 2>&1 | tee outputs/eval_r2_baseline.log | tail -8

echo "=== R2 full $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --ckpt "$FULL" --seed 1000 --out outputs/eval_r2 2>&1 | tee outputs/eval_r2_full.log | tail -8

echo "ALL FOUR EVALS DONE"
