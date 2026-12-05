"""E1: strength sweep with RSC (steer-to-every-cell, 4 rotations). Wraps v3_lib.run_sweep (unchanged); steering strengths only (no masking sweep).
Only missing files are computed; existing files in logs/clean_v3/eval600 are never overwritten (beta 3 and 10000 already exist for the first 20 random sets)."""
import argparse, sys, time
from pathlib import Path
import os
REPO = Path(os.environ.get("VIS_HEAD_REPO", "/mnt/abka03/Projects/vis-head")); sys.path.insert(0, str(REPO / "experiments" / "73_clean_v3")); sys.path.insert(0, str(REPO))
import v3_lib as V
p = argparse.ArgumentParser(); p.add_argument("--settings", required=True); p.add_argument("--n-items", type=int, default=100); p.add_argument("--R", type=int, default=10)
p.add_argument("--steer", default="1,10,100"); p.add_argument("--k", type=int, default=100); a = p.parse_args()
items = V.load_items()[:a.n_items]; M = V.K.Model(); t0 = time.time()
V.run_sweep(M, items, a.settings.split(","), a.k, [float(x) for x in a.steer.split(",")], [], a.R, log=lambda m: print(f"{time.strftime('%H:%M:%S')} {m} ({time.time()-t0:.0f}s)", flush=True))
print("ALL_DONE", flush=True)
