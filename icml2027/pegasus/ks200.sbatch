#!/bin/bash
# Main grid at the ablation-optimal size k=200 (all 199 items, R=20). Usage: sbatch ks200.sbatch <setting>
#SBATCH -J ks200
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
S=$1
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) setting=$S"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$W/repo/experiments/73_clean_v3" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 PYTHONPATH=$W/repo V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600 KS_DIR=ksweep_k200_full
    python ksweep_v3.py run --settings $S --n-items 199 --R 20 --ks 200"
