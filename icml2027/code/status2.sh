#!/bin/bash
# Read-only status of the "do all" jobs (2026-12-02): p0 p1 e11r e12g e14 e16 e17 e21 e24. Complements status.sh.
ssh -o BatchMode=yes pegasus 'W=/netscratch/kadir/work/vis-head-icml; echo "=== $(date "+%F %H:%M") ==="
echo "--- running/queued"; squeue -u kadir -h -o "%i %j %T %M %R" | grep -E " (p0|p1|e11r|e12g|e14|e16|e17|e21|e24|e6b) "
echo "--- finished in last 6 h"; sacct -S now-6hours -X -n -o JobID,JobName%8,State%12,Elapsed | grep -E " (p0|p1|e11r|e12g|e14|e16|e17|e21|e24|e6b) "
echo "--- GPU use"; for j in $(squeue -u kadir -h -t R -o "%i %j" | grep -E " (p0|p1|e11r|e12g|e14|e16|e17|e21|e24|e6b)$" | cut -d" " -f1); do echo "$j $(srun --jobid=$j --overlap nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | head -1)"; done
echo "--- progress"; c(){ find "$1" -name "$2" 2>/dev/null | wc -l; }
echo "E15/E20 disc per-strip files: $(ls $W/p0/persample 2>/dev/null | tr "\n" " ")"
echo "E20 units done $(ls $W/p0/out/claims 2>/dev/null | grep -c e20) ; E3 $(ls $W/p0/out/claims 2>/dev/null | grep -c e3_)"
echo "P1 units done: $(find $W/p1/out/claims -name done 2>/dev/null | wc -l)  (e18dip 52, e18col 22, e22 80, e25 44, e16 84, e19 ~252, e23 84)"
for m in e18dip e18col e22 e25 e16 e19 e23; do echo "  $m $(find $W/p1/out/claims -path "*${m}_*" -name done 2>/dev/null | wc -l)"; done
echo "E11-R files: $(find $W/e11/root/eval -name "rand0*.json" 2>/dev/null | wc -l) of 280"
echo "E12g: screen $(ls $W/e12g/full/screen 2>/dev/null | wc -l)/400 heads $(c $W/e12g/full/heads "chunk_*.json")/1040"
echo "E16 per-strip: $(c $W/e16/out/per_strip "*.npy")/800 ; E17 swap $(ls $W/e17/out/swap 2>/dev/null | wc -l)/100 ksweep units $(find $W/e17/out/claims -path "*ks_*" -name done 2>/dev/null | wc -l)/792"
echo "E21 units $(find $W/e21/out/claims -name done 2>/dev/null | wc -l)/300 ; E24 discovery means $(ls $W/e24/results/llava_1_5_7b/discovery/mean 2>/dev/null | wc -l)/12 ; E6b eval units $(find $W/e6b/out/claims -name done -path "*eval_*" 2>/dev/null | wc -l)/212"'
