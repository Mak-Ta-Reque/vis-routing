#!/bin/bash
# E11 on Gemma-4-E4B (k=29, beta=3; same head groups as the paper Gemma-4 table). Usage: sbatch e11g.sbatch [run.py args] or SMOKE=1 sbatch e11g.sbatch
# Weights copied from 172.16.32.34 to $W/hf (HF_HOME). Results: $E/root_gemma4 (new folder).
#SBATCH -J e11g
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=128G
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
    export HF_HUB_OFFLINE=1 GRIDKIT_REPO=$E/gridrepo GRIDKIT_RESULTS=$E/gridrepo/results E11_DATA=$E/data E11_ROOT=$E/root_gemma4 HF_HOME=$W/hf E11_MODEL=gemma4_e4b_it E11_K=29 E11_SMOKE_N=1 PYTHONPATH=$E/gridrepo:$E/code
    if [ \"$SCRIPT\" = smoke.py ]; then python $SCRIPT $ARGS; exit; fi
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1     # ~16.6 GB per Gemma-4 worker, 10% margin (user 2026-11-30: fill large GPUs)
    echo \"GPU memory \$MEM MiB -> \$N workers\"
    for i in \$(seq \$N); do python $SCRIPT $ARGS > /netscratch/kadir/logs/slurm/e11g-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
