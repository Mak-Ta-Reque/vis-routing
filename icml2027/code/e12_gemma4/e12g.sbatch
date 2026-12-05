#!/bin/bash
# E12 on Gemma-4-E4B (k=29). Usage: sbatch e12g.sbatch test|full   (test = testrun.py on 10 photos; full = run.py, N workers)
#SBATCH -J e12g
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
W=/netscratch/kadir/work/vis-head-icml; E=$W/e12; C=$W/e12g/code; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$C" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 HF_HOME=$W/hf GRIDKIT_REPO=$R GRIDKIT_RESULTS=$R/results E12_DATA=$E/data E12_IMAGES=$E/images E12_ITEMS=items_v4.json E12_MODEL=gemma4_e4b_it E12_K=29 PYTHONPATH=$R:$C
    if [ $MODE = test ]; then E12_OUT=$W/e12g/testrun python testrun.py --n 10; exit; fi
    export E12_OUT=$W/e12g/import_unused E12_ROOT=$W/e12g/full
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
    for i in \$(seq \$N); do python run.py > /netscratch/kadir/logs/slurm/e12g-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
