#!/bin/bash
# E26 full run (icml2027/code/e26_language/run.py, SPEC sections 1-4, 7). Workers per GPU from GPU memory (~20 GB per worker:
# HotpotQA prompts are ~1,900 tokens with eager attention). Usage: sbatch e26.sbatch [run.py args]; env ROOT_TAG, WORKERS.

#SBATCH -J e26
#SBATCH -p A100-IML,RTXA6000,A100-PCI,L40S,A100-40GB
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e26; E12=$W/e12; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
ARGS="$*"; echo "job $SLURM_JOB_ID on $(hostname) args=$ARGS"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 GRIDKIT_REPO=$R GRIDKIT_RESULTS=$R/results E12_CODE=$E12/code E12_DATA=$E12/data E12_IMAGES=$E12/images E12_OUT=$E12/out/import_unused E26_DATA=$E/data E26_OUT=$E/out/import_unused E26_ROOT=$E/out/${ROOT_TAG:-full} PYTHONPATH=$R:$E12/code:$E/code
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
    N=\${WORKERS:-\$(( (MEM * 9 / 10) / 20000 ))}; [ \"\$N\" -lt 1 ] && N=1
    echo \"GPU memory \$MEM MiB -> \$N workers\"
    for i in \$(seq \$N); do python $E/code/run.py $ARGS > /netscratch/kadir/logs/slurm/e26-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
