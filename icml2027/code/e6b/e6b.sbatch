#!/bin/bash
# E6b Qwen3.5-9B hybrid (full-attention + GatedDeltaNet) head finding + tests (icml2027/code/e6b). Usage: sbatch e6b.sbatch test|disc|screen|eval
#SBATCH -J e6b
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
W=/netscratch/kadir/work/vis-head-icml; E=$W/e6b; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 HF_HOME=$W/hf PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3
    export V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet E6B_STRIPS=$W/e24/disc4b/strips E6B_OUT=$E/out
    if [ $MODE = test ]; then export E6B_OUT=$E/test; python e6b.py test; exit; fi
    if [ $MODE = g5test ]; then export G5_OUT=$E/g5_test; python g5.py --n 4 --grids 2; exit; fi
    if [ $MODE = g5 ]; then export G5_OUT=$E/g5; python g5.py --n 200 --grids 100; exit; fi
    if [ $MODE = sanity ]; then export E6B_OUT=$E/test; python e6b.py sanity; exit; fi
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 24000 ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
    for i in \$(seq \$N); do python e6b.py $MODE > /netscratch/kadir/logs/slurm/e6b-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 30; done; wait"
