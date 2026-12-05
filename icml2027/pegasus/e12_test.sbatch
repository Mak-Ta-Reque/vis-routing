#!/bin/bash
# E12 test run (icml2027/code/e12_coco_caption/SPEC.md section 4): checks T1-T7 on 10 photos, Qwen3-VL-8B. One small job, one process
# (a check, not a production run; production runs pack several workers per GPU).
#SBATCH -J e12-test
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-03:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e12; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname)"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 GRIDKIT_REPO=$R GRIDKIT_RESULTS=$R/results E12_DATA=$E/data E12_IMAGES=$E/images E12_OUT=$E/out/${TAG:-testrun} E12_ITEMS=${ITEMS:-items.json} PYTHONPATH=$R:$E/code
    python testrun.py --n ${N:-10} --start ${START:-0}"
