#!/bin/bash
# E11 worker (8 benchmarks, QA grids). Usage: sbatch e11.sbatch [run.py args...]   or   SMOKE=1 sbatch e11.sbatch
#SBATCH -J e11
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e11; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
ARGS="$*"; SCRIPT=run.py; [ "${SMOKE:-0}" = 1 ] && SCRIPT=smoke.py
echo "job $SLURM_JOB_ID on $(hostname) script=$SCRIPT args=$ARGS"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 GRIDKIT_REPO=$E/gridrepo GRIDKIT_RESULTS=$E/gridrepo/results E11_DATA=$E/data E11_ROOT=$E/root PYTHONPATH=$E/gridrepo:$E/code
    python $SCRIPT $ARGS"
