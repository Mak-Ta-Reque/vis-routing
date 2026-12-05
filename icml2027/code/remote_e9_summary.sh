#!/bin/bash
G=/mnt/hdd/abka03_data/vis-head; source $G/remote_env.sh
export GRIDKIT_DATA=$G/grid_data GRIDKIT_RESULTS=$G/grid_results PYTHONPATH=$G/grid-eval:$G/pylib_extra CUDA_VISIBLE_DEVICES=""
$PY $G/icml2027/code/e9_summary.py $1 $G/icml2027/E9_$1.csv
