#!/bin/bash
# E16 gradient x activation head finder, discovery stage (icml2027/code/e16). Usage: sbatch e16.sbatch [n_strips]  (test: 3)
# Test stage afterwards: cd $W/p1/code && sbatch p1.sbatch e16
#SBATCH -J e16
#SBATCH -p A100-IML,A100-80GB,H100,H200
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
N=${1:-200}
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e16; R=$W/e11/gridrepo; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) n=$N"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 GRIDKIT_REPO=$R PYTHONPATH=$R E16_STRIPS=$W/e24/disc4b/strips
    if [ $N -le 5 ]; then export E16_OUT=$E/test; else export E16_OUT=$E/out; fi
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); W2=\$(( MEM / 40000 )); [ \$W2 -lt 1 ] && W2=1; [ $N -le 5 ] && W2=1; echo \"\$W2 workers\"
    for i in \$(seq \$W2); do python e16_discover.py --n $N > /netscratch/kadir/logs/slurm/e16-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 30; done; wait"
