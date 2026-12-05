#!/bin/bash
# Usage: remote_run.sh <gpu> <e0|e1> [settings]   (runs on 172.16.32.34; only GPU 2 or 4 may be passed)
GPU=$1; MODE=$2; SETTINGS=$3
case "$GPU" in 2|4) ;; *) echo "GPU $GPU not allowed"; exit 1;; esac
source /mnt/hdd/abka03_data/vis-head/remote_env.sh
D=/mnt/hdd/abka03_data/vis-head/icml2027
export VIS_HEAD_REPO=$D/repo PYTHONPATH=$D/repo V3_ROOT=$D/root V3_DATA=$D/repo/data/clean_grid_v3 CUDA_VISIBLE_DEVICES=$GPU
cd $D/repo/icml2027/code; L=$D/logs; mkdir -p $L
if [ "$MODE" = e0 ]; then
  $PY e0_determinism.py --tag A > $L/E0_A.log 2>&1
  $PY e0_determinism.py --tag B > $L/E0_B.log 2>&1
else
  $PY e1_sweep.py --settings $SETTINGS --n-items 100 --R 10 --steer 1,10,100 > $L/E1_gpu$GPU.log 2>&1
fi
