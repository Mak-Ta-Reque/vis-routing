#!/bin/bash
# E17 Gemma-4 mechanism checks (icml2027/code/e17/e17.py). Usage: sbatch e17.sbatch gate|swap|ksweep [n_items]
#SBATCH -J e17
#SBATCH -p A100-IML,A100-80GB,H100,H200,A100-PCI,RTXA6000,L40S
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
MODE=$1; NI=${2:-0}
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e17; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 HF_HOME=$W/hf GRIDKIT_REPO=$R GRIDKIT_DATA=$W/e24/grid_data GRIDKIT_RESULTS=$E/results PYTHONPATH=$R E17_OUT=$E/out
    if [ $MODE = gate ]; then python e17.py gate $NI; exit; fi
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 20000 ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
    for i in \$(seq \$N); do python e17.py $MODE $NI > /netscratch/kadir/logs/slurm/e17-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
