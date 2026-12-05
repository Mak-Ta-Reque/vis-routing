#!/bin/bash
# P1 grid experiments (icml2027/code/p1_grid). Usage: [SCRIPT=p1b_grid.py P1B_R=1] sbatch p1.sbatch <mode> [n_items]   (n_items>0 = test run)
#SBATCH -J p1
#SBATCH -p A100-IML,A100-80GB,H100,H200,A100-PCI,RTXA6000,L40S
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
MODE=$1; NI=${2:-0}; SCRIPT=${SCRIPT:-p1_grid.py}
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; P=$W/p1; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE n_items=$NI"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$P/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3
    export E16_OUT=$W/e16/out P1B_R=${P1B_R:-20} V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600 PERSAMPLE=$P/persample_old
    if [ $NI -gt 0 ]; then export P1_OUT=$P/test; N=1; else export P1_OUT=$P/out
      MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1; fi
    echo \"\$N workers\"
    for i in \$(seq \$N); do python $SCRIPT $MODE --n-items $NI > /netscratch/kadir/logs/slurm/p1-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
