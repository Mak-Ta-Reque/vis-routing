#!/bin/bash
# E14 Gemma-4 hook and attention check (icml2027/code/e14/e14.py). Usage: sbatch e14.sbatch [test]
#SBATCH -J e14
#SBATCH -p A100-IML,A100-80GB,H100,A100-PCI,RTXA6000,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-06:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e14; VENV=vlm; MODE=${1:-full}
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 HF_HOME=$W/hf GRIDKIT_REPO=$W/e11/gridrepo GRIDKIT_RESULTS=$W/e11/gridrepo/results PYTHONPATH=$W/e11/gridrepo VIR_IMAGENET_ROOT=$W/imagenet E14_ITEMS=$E/code/items_e14.json
    if [ $MODE = test ]; then export E14_OUT=$E/test E14_NA=1 E14_NB=1; else export E14_OUT=$E/out; fi
    python e14.py"
