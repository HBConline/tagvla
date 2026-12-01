#!/bin/bash
# Robustness profile: pose ablation x sensory degradation (50 paired seeds)
cd "$(dirname "$0")/.."
export PYTHONUTF8=1
PY=.venv/Scripts/python
BASE=D:/tagvla_ckpts/baseline/pretrained_model
FULL=C:/tagvla_ckpts/full/pretrained_model
OUT=outputs/eval_ablate

echo "=== E1 zero-clean $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --pose-feed zero \
  --ckpt $FULL --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e1.log | tail -3

echo "=== E2 box-clean $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --pose-feed box \
  --ckpt $FULL --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e2.log | tail -3

echo "=== E3 baseline-hard $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --no-pose --domain hard \
  --ckpt $BASE --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e3.log | tail -3

echo "=== E4 correct-hard $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --pose-feed correct --domain hard \
  --ckpt $FULL --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e4.log | tail -3

echo "=== E5 zero-hard $(date +%H:%M:%S) ==="
$PY scripts/eval_dodeca_sim.py --trials 50 --pose --pose-feed zero --domain hard \
  --ckpt $FULL --seed 0 --out $OUT 2>&1 | tee outputs/ablate_e5.log | tail -3

echo "ALL FIVE ABLATION RUNS DONE"
