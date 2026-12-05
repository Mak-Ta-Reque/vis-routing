#!/bin/bash
# E12 full run (icml2027/code/e12_coco_caption/run.py, SPEC v4). Workers per GPU from GPU memory (~18 GB per Qwen3-VL-8B worker,
# 10% margin; user 2026-11-30: fill large GPUs). Usage: sbatch e12.sbatch [run.py args]; env ROOT_TAG (default full), WORKERS.
#SBATCH -J e12
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e12; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
ARGS="$*"; echo "job $SLURM_JOB_ID on $(hostname) args=$ARGS"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 GRIDKIT_REPO=$R GRIDKIT_RESULTS=$R/results E12_DATA=$E/data E12_IMAGES=$E/images E12_ITEMS=items_v4.json E12_OUT=$E/out/import_unused E12_ROOT=$E/out/${ROOT_TAG:-full} PYTHONPATH=$R:$E/code
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1
    echo \"GPU memory \$MEM MiB -> \$N workers\"
    for i in \$(seq \$N); do python run.py $ARGS > /netscratch/kadir/logs/slurm/e12-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
