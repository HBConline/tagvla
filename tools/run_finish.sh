#!/bin/bash
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY=.venv/Scripts/python
BASE=D:/tagvla_ckpts/baseline/pretrained_model
FULL=C:/tagvla_ckpts/full/pretrained_model
OUT=outputs/eval_ablate

echo "=== E5 resume $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --pose-feed zero --domain hard \
  --ckpt $FULL --seed 0 --out $OUT --resume 2>&1 | tee outputs/ablate_e5b.log | tail -3

echo "=== E3 baseline-hard $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --no-pose --domain hard \
  --ckpt $BASE --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e3.log | tail -3

echo "=== E4 redo $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --pose-feed correct --domain hard \
  --ckpt $FULL --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e4b.log | tail -3

echo "FINISH RUNS DONE"
