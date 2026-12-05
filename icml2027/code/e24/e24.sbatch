#!/bin/bash
# E24 third model family: LLaVA-1.5-7B through gridkit (own discovery, screen, head groups k=89 = 8.7% of 1,024 heads, gates, eval).
# Usage: sbatch e24.sbatch test|disc|screen|post     (test: gates on 4 items + discovery on 4 strips + screen 10 grids)
#SBATCH -J e24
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
W=/netscratch/kadir/work/vis-head-icml; E=$W/e24; R=$W/e11/gridrepo; VENV=vlm; M=llava_1_5_7b
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$R" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 HF_HOME=$E/hf GRIDKIT_REPO=$R GRIDKIT_DATA=$E/grid_data PYTHONPATH=$R
    L=/netscratch/kadir/logs/slurm/e24-$SLURM_JOB_ID; ST=$E/disc4b/strips
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1
    case $MODE in
      test) export GRIDKIT_RESULTS=$E/test
            python $E/code/e24_cli.py screen --model $M --datasets imagenet --limit 12 > \$L-screen.log 2>&1
            python $E/code/e24_cli.py discover --model $M --strips \$ST --n 4 > \$L-disc.log 2>&1
            python $E/code/e24_cli.py gates --model $M --n-items 4 > \$L-gates.log 2>&1 ;;
      disc) export GRIDKIT_RESULTS=$E/results; echo \"\$N workers\"
            for i in \$(seq \$N); do python $E/code/e24_cli.py discover --model $M --strips \$ST --n 600 > \$L-disc-w\$i.log 2>&1 & sleep 20; done; wait ;;
      screen) export GRIDKIT_RESULTS=$E/results; python $E/code/e24_cli.py screen --model $M --datasets imagenet > \$L-screen.log 2>&1 ;;
      evalonly) export GRIDKIT_RESULTS=$E/results; echo \"\$N workers\"
            for i in \$(seq \$N); do python $E/code/e24_cli.py eval --model $M --dataset imagenet --split test --n-dev 0 --n-test 50 --k 89 --R 20 --beta 3 > \$L-eval-w\$i.log 2>&1 & sleep 20; done; wait ;;
      post) export GRIDKIT_RESULTS=$E/results
            python $E/code/e24_cli.py make-headsets --model $M --k 89 --R 50 > \$L-post.log 2>&1
            python $E/code/e24_cli.py gates --model $M --n-items 12 >> \$L-post.log 2>&1; echo \"\$N workers\"
            for i in \$(seq \$N); do python $E/code/e24_cli.py eval --model $M --dataset imagenet --split test --n-dev 0 --n-test 50 --k 89 --R 20 --beta 3 > \$L-eval-w\$i.log 2>&1 & sleep 20; done; wait ;;
    esac
    echo MODE_DONE"
