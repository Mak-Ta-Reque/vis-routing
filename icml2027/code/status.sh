#!/bin/bash
# Status of the vis-head ICML runs (read-only): Pegasus jobs of this project (names e11*, e12*), their GPU use, progress
# counters, and GPUs 2 and 4 on 172.16.32.34. Used by the 4-hourly status report (user 2026-11-30). Touches no job.
echo "=== $(date '+%F %H:%M') ==="
ssh pegasus 'W=/netscratch/kadir/work/vis-head-icml
echo "--- Pegasus: running/queued project jobs"
squeue -u $USER -h -o "%i %j %T %M %N %b" | grep -E " e[12][0-9]" || echo "(none)"
echo "--- Pegasus: project jobs finished in the last 4 h"
sacct -u $USER -X -n -S now-4hours -o JobID,JobName%14,State,Elapsed,AllocTRES%40 | grep -E " e[12][0-9]" | grep -v RUNNING || echo "(none)"
echo "--- Pegasus: GPU use of running project jobs (name, mem used/total MiB, util %)"
for j in $(squeue -u $USER -h -t R -o "%i %j" | awk "\$2 ~ /^e[12][0-9]/ {print \$1}"); do
  echo "$j $(srun --jobid=$j --overlap nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | tr "\n" " ")"
done
echo "--- Progress E11 Gemma-4 (screened / bounds / eval units of 84)"
R=$W/e11/root_gemma4; for b in imagenet vaw countbench cvbench mathvista mmstar spatial457; do
  echo "$b screen=$(ls $R/screen/$b 2>/dev/null | grep -c grid_) bounds=$(ls $R/bounds/$b 2>/dev/null | grep -c item_) eval=$(find $R/eval/$b -name S.json 2>/dev/null | wc -l)"; done
echo "--- Progress E12 full run (Qwen3-VL-8B): screened photos of 400, head units of 1040 (52 groups x 20 chunks)"; F=$W/e12/out/full; echo "screen=$(ls $F/screen 2>/dev/null | grep -c photo_) heads=$(find $F/heads -name "chunk_*.json" 2>/dev/null | wc -l)"; grep -h "kept:" /netscratch/kadir/logs/slurm/e12-38698[23]*-w1.log 2>/dev/null | tail -1; echo "--- Progress E26 language side effects: units done (base 15, A 12, B 780, C 1380)"; F=$W/e26/out/full; for c in base A B C; do echo "$c=$(find $F/$c -name "chunk_*.json" 2>/dev/null | wc -l)"; done; [ -f $W/e12/out/testrun/testrun.json ] && python3 -c "import json;d=json.load(open(\"$W/e12/out/testrun/testrun.json\"));print(len(d[\"photos\"]),\"photos done\");print(json.dumps(d.get(\"checks\",{}),indent=0))"
'
echo "--- 172.16.32.34 GPUs 2 and 4 (index, mem used MiB, util %)"
ssh 172.16.32.34 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | sed -n "3p;5p"' 2>/dev/null || echo "(unreachable)"
