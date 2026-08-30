#!/bin/bash
# Runs general_headfinding_eval.ipynb inside a detached `screen` session,
# so it keeps going after you disconnect. Log goes to logs/general_headfinding_run.log.
#
# Usage:   scripts/run_general_headfinding_screen.sh
# Watch:   screen -r headfinding   (Ctrl-A then D to detach again)
# Status:  screen -ls
# Tail:    tail -f logs/general_headfinding_run.log

screen -dmS headfinding bash -c '
source ~/miniconda3/etc/profile.d/conda.sh
conda activate virheads
cd /mnt/abka03/Projects/vis-head
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=-1 \
  --ExecutePreprocessor.kernel_name=python3 \
  general_headfinding_eval.ipynb \
  > logs/general_headfinding_run.log 2>&1
echo "EXIT CODE: $?" >> logs/general_headfinding_run.log
'
echo "Launched in screen session 'headfinding'. Use: screen -r headfinding"
