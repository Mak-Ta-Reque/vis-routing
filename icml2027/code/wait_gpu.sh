#!/bin/bash
# Wait until the local GPU has at least $1 MiB free (default 18000). Never kills anything.
NEED=${1:-18000}
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  [ "$FREE" -ge "$NEED" ] && break
  sleep 60
done
