#!/bin/bash
# G2 redundancy test. Usage: sbatch g2.sbatch qwen|gemma|llava|llavak [n_items settings]   (n_items > 0 = test run: 1 worker)
#SBATCH -J g2
#SBATCH -p A100-IML,A100-80GB,H100,H200,A100-PCI,RTXA6000,L40S
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
MODE=$1; NI=${2:-0}; SET=${3:-}
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/g2; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE n_items=$NI settings=$SET"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1
    if [ $NI -gt 0 ]; then export G2_OUT=$E/test; else export G2_OUT=$E/out; fi
    SA=''; [ -n '$SET' ] && SA='--settings $SET'
    case $MODE in
      qwen)   export PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3 V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600
              CMD=\"python g2_qwen.py --n-items \$([ $NI -gt 0 ] && echo $NI || echo 100) \$SA\"; PER=18000 ;;
      gemma)  export PYTHONPATH=$R GRIDKIT_REPO=$R GRIDKIT_DATA=$W/e24/grid_data GRIDKIT_RESULTS=$W/e17/results HF_HOME=$W/hf
              CMD=\"python g2_gridkit.py --model gemma4_e4b_it --mode halves --n-items $NI \$SA\"; PER=20000 ;;
      llava)  export PYTHONPATH=$R GRIDKIT_REPO=$R GRIDKIT_DATA=$W/e24/grid_data GRIDKIT_RESULTS=$W/e24/results HF_HOME=$W/e24/hf
              CMD=\"python g2_gridkit.py --model llava_1_5_7b --mode halves --n-items $NI \$SA\"; PER=18000 ;;
      llavak) export PYTHONPATH=$R GRIDKIT_REPO=$R GRIDKIT_DATA=$W/e24/grid_data GRIDKIT_RESULTS=$W/e24/results HF_HOME=$W/e24/hf
              CMD=\"python g2_gridkit.py --model llava_1_5_7b --mode ksweep --n-items $NI \$SA\"; PER=18000 ;;
    esac
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / PER ))}; [ \"\$N\" -lt 1 ] && N=1
    [ $NI -gt 0 ] && N=1; echo \"\$N workers: \$CMD\"
    for i in \$(seq \$N); do eval \$CMD > /netscratch/kadir/logs/slurm/g2-$SLURM_JOB_ID-$MODE-w\$i.log 2>&1 & sleep 25; done; wait"
