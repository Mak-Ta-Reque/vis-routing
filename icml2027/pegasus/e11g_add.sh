#!/bin/bash
# Add N more Gemma-4 E11 workers to an already running e11g job (same GPU, Slurm step with --overlap). Usage: e11g_add.sh JOBID N
# Reason: one worker uses ~16.6 GB of an 80 GB A100 (user 2026-11-30: fill large GPUs).
J=$1; N=${2:-3}
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e11; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
ARGS="--model gemma4_e4b_it --k-steer 29 --k-hide 29 --beta 3 --R 0 --benches imagenet vaw countbench cvbench mathvista mmstar spatial457"
srun --jobid=$J --overlap --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate
    export HF_HUB_OFFLINE=1 GRIDKIT_REPO=$E/gridrepo GRIDKIT_RESULTS=$E/gridrepo/results E11_DATA=$E/data E11_ROOT=$E/root_gemma4 HF_HOME=$W/hf PYTHONPATH=$E/gridrepo:$E/code
    for i in \$(seq $N); do python run.py $ARGS > /netscratch/kadir/logs/slurm/e11g-$J-add\$i.log 2>&1 & sleep 20; done; wait"
