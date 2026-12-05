#!/bin/bash
# E11 on Gemma-4-E4B (172.16.32.34, GPUs 2 and 4 only). Usage: remote_e11g.sh smoke | run
# Head groups: k=29 (8.7% of 336 heads, same groups as the paper's Gemma-4 table), steering beta=3, knockout -1e4.
# Writes only under $G/icml2027/e11g (new folder).
G=/mnt/hdd/abka03_data/vis-head; source $G/remote_env.sh; E=$G/icml2027/e11g
export GRIDKIT_REPO=$G/grid-eval GRIDKIT_RESULTS=$G/grid_results E11_DATA=$E/data E11_ROOT=$E/root PYTHONPATH=$G/grid-eval:$G/pylib_extra:$G/repo:$E/code HF_HUB_OFFLINE=1
cd $E/code
if [ "$1" = smoke ]; then
  CUDA_VISIBLE_DEVICES=2 E11_MODEL=gemma4_e4b_it E11_K=29 E11_SMOKE_N=1 $PY smoke.py > $E/logs/smoke.log 2>&1
else
  shift; B="${*:-imagenet vaw countbench cvbench mathvista mmstar spatial457}"
  for GPU in 2 4; do
    CUDA_VISIBLE_DEVICES=$GPU nohup $PY run.py --model gemma4_e4b_it --k-steer 29 --k-hide 29 --beta 3 --R 0 --benches $B > $E/logs/run_gpu$GPU.log 2>&1 &
  done
  wait; echo "$(date) E11G_DONE" >> $E/logs/done.log
fi
