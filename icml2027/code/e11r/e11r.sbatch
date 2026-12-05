#!/bin/bash
# E11-R (icml2027 LIMITATIONS_PLAN L4, user 2026-12-02 "do all"): 10 layer-matched random groups (k=100, both tests) for 4 settings
# (best cm-ref-qsp, second co-ord-out, last-token co-ref-last and cm-ref-last) on the 7 E11 benchmarks, same items/bounds as E11.
# Uses the unchanged E11 runner (run.py --phase eval --R 10); new files rand000..rand009.json next to S.json. Usage: sbatch e11r.sbatch
#SBATCH -J e11r
#SBATCH -p A100-IML,A100-80GB,H100,H200,A100-PCI,RTXA6000,L40S
#SBATCH --gpus=1
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 1-00:00:00
#SBATCH -o /netscratch/kadir/logs/slurm/%x-%j.out
#SBATCH -e /netscratch/kadir/logs/slurm/%x-%j.out
set -euo pipefail
source /netscratch/kadir/cluster/env.sh
W=/netscratch/kadir/work/vis-head-icml; E=$W/e11; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname)"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$E/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 GRIDKIT_REPO=$E/gridrepo GRIDKIT_RESULTS=$E/gridrepo/results E11_DATA=$E/data E11_ROOT=$E/root PYTHONPATH=$E/gridrepo:$E/code
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
    for i in \$(seq \$N); do python run.py --model qwen3_vl_instruct --phase eval --R 10 --n-test 50 --k-steer 100 --k-hide 100 --benches imagenet vaw countbench cvbench mathvista mmstar spatial457 --settings comics_referring_qspan coco_ordinal_out coco_referring_last comics_referring_last > /netscratch/kadir/logs/slurm/e11r-$SLURM_JOB_ID-w\$i.log 2>&1 & sleep 20; done; wait"
