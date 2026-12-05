#!/bin/bash
# E21 R=500 knockout random groups (icml2027/code/e21/e21.py). Usage: sbatch e21.sbatch [n_items max_block]  (test: 2 1)
# Lowest priority of the plan: submitted with --nice so other jobs go first.
#SBATCH -J e21
#SBATCH -p A100-IML,A100-80GB,H100,H200,A100-PCI,RTXA6000,L40S
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 1-00:00:00
#SBATCH --nice=100
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
NI=${1:-0}; MB=${2:-0}
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e21; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) n_items=$NI max_block=$MB"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3
    export V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600
    if [ $NI -gt 0 ]; then export E21_OUT=$E/test; N=1; else export E21_OUT=$E/out
      MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1; fi
    echo \"\$N workers\"
    for i in \$(seq \$N); do python e21.py --n-items $NI --max-block $MB > /netscratch/kadir/logs/slurm/e21-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
