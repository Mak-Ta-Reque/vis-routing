#!/bin/bash
# G1 greedy causal head selection (Qwen3-VL-8B). Usage: sbatch g1.sbatch search|eval|test
#   test = search with 10 candidates, 2 steps, 4 dev items, 1 worker (output $W/g1/test)
#SBATCH -J g1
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
W=/netscratch/kadir/work/vis-head-icml; E=$W/g1; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3
    export V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600 E16_OUT=$W/e16/out
    if [ $MODE = test ]; then export G1_OUT=$E/test; python g1.py search --k-max 2 --dev 4 --cands 10 --chunk 5; exit; fi
    export G1_OUT=$E/out
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
    for i in \$(seq \$N); do python g1.py $MODE > /netscratch/kadir/logs/slurm/g1-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 25; done; wait"
