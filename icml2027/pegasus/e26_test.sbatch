#!/bin/bash
# E26 test run (icml2027/code/e26_language/SPEC.md section 5): checks L1-L6, Qwen3-VL-8B, one process (a check, not production).
#SBATCH -J e26-test
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 0-03:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e26; E12=$W/e12; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname)"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export HF_HUB_OFFLINE=1 GRIDKIT_REPO=$R GRIDKIT_RESULTS=$R/results E12_CODE=$E12/code E12_DATA=$E12/data E12_IMAGES=$E12/images E12_OUT=$E12/out/import_unused E26_DATA=$E/data E26_OUT=$E/out/\${TAG:-testrun} PYTHONPATH=$R:$E12/code:$E/code
    python $E/code/testrun.py"
