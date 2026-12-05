#!/bin/bash
# E9: ImageNet test grids (50 items, R=20, beta=3) for Gemma-4 (k=29) then Gemma-3n (k=24). 172.16.32.34 GPUs 2 and 4 only.
# Waits until E8 has finished. Outputs: grid_results/<model>/eval/imagenet/test50 (new folder; existing files are never overwritten).
G=/mnt/hdd/abka03_data/vis-head; source $G/remote_env.sh
export GRIDKIT_DATA=$G/grid_data GRIDKIT_RESULTS=$G/grid_results PYTHONPATH=$G/grid-eval:$G/pylib_extra HF_HUB_OFFLINE=1
L=$G/icml2027/logs
while pgrep -f e8_suppress_gridkit > /dev/null; do sleep 60; done
echo "$(date) E8 finished, starting E9" >> $L/E9.log
for MK in "gemma4_e4b_it 29" "gemma3n_e4b_it 24"; do
  set -- $MK; M=$1; K=$2
  for GPU in 2 4; do
    CUDA_VISIBLE_DEVICES=$GPU $PY -m gridkit.cli eval --model $M --dataset imagenet --split test50 --n-dev 30 --n-test 50 --k $K --R 20 --beta 3 > $L/E9_${M}_gpu$GPU.log 2>&1 &
  done
  wait
  echo "$(date) E9 $M finished" >> $L/E9.log
done
echo "$(date) E9 ALL_DONE" >> $L/E9.log
