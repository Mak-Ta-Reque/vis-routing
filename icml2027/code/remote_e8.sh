#!/bin/bash
# Usage: remote_e8.sh <gpu 2|4> <settings> [extra args]   (172.16.32.34 only; never GPU 1 or 3)
GPU=$1; SET=$2; shift 2
case "$GPU" in 2|4) ;; *) echo "GPU $GPU not allowed"; exit 1;; esac
G=/mnt/hdd/abka03_data/vis-head
source $G/remote_env.sh
export GRIDKIT_DATA=$G/grid_data GRIDKIT_RESULTS=$G/grid_results PYTHONPATH=$G/grid-eval:$G/pylib_extra CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
cd $G/icml2027
$PY $G/icml2027/code/e8_suppress_gridkit.py --model gemma4_e4b_it --dataset coco --k 29 --settings $SET --out $G/icml2027/e8 "$@"
