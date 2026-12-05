#!/bin/bash
# E2 on Pegasus. Usage: sbatch e2.sbatch <setting> <E2|E2test> [extra args...]   (positional: --export splits on commas)
#SBATCH -J e2-rsc
#SBATCH -p A100-IML,RTX3090,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
SETTINGS=$1; OUTSUB=$2; shift 2; EXTRA="$*"
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml
VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) partition $SLURM_JOB_PARTITION settings=$SETTINGS extra=${EXTRA:-}"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$W/repo/icml2027/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 VIS_HEAD_REPO=$W/repo PYTHONPATH=$W/repo V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet E2_OUT=$W/out/${OUTSUB:-E2}
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    python -c 'import transformers, torch; print(\"transformers\", transformers.__version__, \"torch\", torch.__version__)'
    python e2_textpreserve_grid.py --settings $SETTINGS ${EXTRA:-}"
