#!/bin/bash
# P0 chain, local GPU, resumable: E0 (A, B, compare) then E1 (strength sweep, new strengths). Each stage waits for free GPU memory first.
PY=/mnt/abka03/.conda/virheads/bin/python
cd /mnt/abka03/Projects/vis-head/icml2027/code
L=/mnt/abka03/Projects/vis-head/icml2027/logs
./wait_gpu.sh 18000; $PY e0_determinism.py --tag A > $L/E0_A.log 2>&1
./wait_gpu.sh 18000; $PY e0_determinism.py --tag B > $L/E0_B.log 2>&1
$PY e0_determinism.py --tag compare > $L/E0_compare.log 2>&1
ALL=comics_ordinal_last,comics_ordinal_out,comics_ordinal_qspan,comics_referring_last,comics_referring_out,comics_referring_qspan,coco_ordinal_last,coco_ordinal_out,coco_ordinal_qspan,coco_referring_last,coco_referring_out,coco_referring_qspan
./wait_gpu.sh 18000; cd /mnt/abka03/Projects/vis-head/experiments/73_clean_v3
$PY /mnt/abka03/Projects/vis-head/icml2027/code/e1_sweep.py --settings $ALL --n-items 100 --R 10 --steer 1,10,100 > $L/E1.log 2>&1
