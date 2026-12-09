#!/bin/bash
# G9 object-name heads vs question heads (Qwen3-VL-8B). Usage: sbatch g9.sbatch test|disc|mean|eval
#   test = 3 strips per corpus, 1 worker (output $W/g9/out/test/check.json)
#SBATCH -J g9
#SBATCH -p A100-IML,A100-80GB,H100,H200,A100-PCI,RTXA6000,L40S
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
MODE=$1
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/g9; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3
    export V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600 G9_STRIPS=$W/e24/disc4b/strips G9_OUT=$E/out
    if [ $MODE = test ] || [ $MODE = mean ]; then python objspan.py $MODE; exit; fi
    PER=\$([ $MODE = disc ] && echo 26000 || echo 18000)
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / PER ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
    for i in \$(seq \$N); do python objspan.py $MODE > /netscratch/kadir/logs/slurm/g9-$SLURM_JOB_ID-$MODE-w\$i.log 2>&1 & sleep 25; done; wait"
