#!/bin/bash
# P0 grid batch (icml2027/code/p0_grid, SPEC.md). Usage: sbatch p0.sbatch <mode> ; modes:
#   test        : discovery on 5 strips (both cells, both corpora) + E20 3 items + E3 2 items both dtypes (1 worker)
#   disc        : full discovery, 400 strips: comics then coco, cells ordinal_out,referring_qspan_imgmass (1 worker per corpus)
#   e20         : E20 eval, N workers from GPU memory (~18 GB each)
#   e3          : E3 eval, bfloat16 and float32 workers (float32 needs ~36 GB)
#SBATCH -J p0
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
W=/netscratch/kadir/work/vis-head-icml; P=$W/p0; VENV=vlm
IMG=$(cat "$NS/envs/$VENV/.image" 2>/dev/null || echo "$PEG_IMAGE")
echo "job $SLURM_JOB_ID on $(hostname) mode=$MODE"
srun --container-image="$IMG" --container-mounts="$PEG_MOUNTS" --container-workdir="$P/code" \
  bash -c "source $PEG_CFG/env.sh; source $NS/envs/$VENV/bin/activate; set -euo pipefail
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TQDM_DISABLE=1 PYTHONPATH=$W/repo V3_CODE=$W/repo/experiments/73_clean_v3
    export V3_ROOT=$W/root V3_DATA=$W/repo/data/clean_grid_v3 VIR_IMAGENET_ROOT=$W/imagenet DISC_ROOT=$W/disc600 VIR_COMICS_ROOT=$W/data/comics VIR_COCO_ROOT=$W/data/mscoco2024
    L=/netscratch/kadir/logs/slurm/p0-$SLURM_JOB_ID
    MEM=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1); echo \"GPU memory \$MEM MiB\"
    case $MODE in
      test)
        export P0_OUT=$P/test
        python discover.py --repo-root $W/repo --corpus comics --cells ordinal_out,referring_qspan_imgmass,referring_qspan --n-strips 5 --out $P/test/persample > \$L-disc-comics.log 2>&1
        python discover.py --repo-root $W/repo --corpus coco --cells ordinal_out,referring_qspan_imgmass,referring_qspan --n-strips 5 --out $P/test/persample > \$L-disc-coco.log 2>&1
        python grid_eval.py e20 --disc $P/test/persample --n-items 3 --R 1 > \$L-e20.log 2>&1
        python grid_eval.py e3 --dtype bfloat16 --n-items 2 > \$L-e3bf.log 2>&1
        python grid_eval.py e3 --dtype float32 --n-items 2 > \$L-e3fp.log 2>&1 ;;
      disc)
        python discover.py --repo-root $W/repo --corpus comics --cells ordinal_out,referring_qspan_imgmass --n-strips 400 --out $P/persample > \$L-disc-comics.log 2>&1 &
        sleep 30
        python discover.py --repo-root $W/repo --corpus coco --cells ordinal_out,referring_qspan_imgmass --n-strips 400 --out $P/persample > \$L-disc-coco.log 2>&1 &
        wait ;;
      e20)
        export P0_OUT=$P/out; N=\${WORKERS:-\$(( (MEM * 9 / 10) / 18000 ))}; [ \"\$N\" -lt 1 ] && N=1; echo \"\$N workers\"
        for i in \$(seq \$N); do python grid_eval.py e20 --disc $P/persample > \$L-e20-w\$i.log 2>&1 & sleep 20; done; wait ;;
      e3fp)
        export P0_OUT=$P/out; python grid_eval.py e3 --dtype float32 > \$L-e3fp.log 2>&1 ;;
      e3)
        export P0_OUT=$P/out
        python grid_eval.py e3 --dtype bfloat16 > \$L-e3bf.log 2>&1 &
        sleep 20; python grid_eval.py e3 --dtype float32 > \$L-e3fp.log 2>&1 & wait ;;
    esac
    echo MODE_DONE"
