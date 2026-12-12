#!/bin/bash
# E4 - scaling. Run on NODE A (the Swarm manager), in experiments/.
# For 1, 2 and 4 workers, 3 repetitions each: scale the workers, send a burst of
# 600 jobs, wait until all are done, and analyse the saturated throughput.
set -e
cd "$(dirname "$0")"
JOBS="${JOBS:-600}"
for rep in 2; do
  for w in 1 2 4; do
    RUN="e4_w${w}_r${rep}"
    echo "=== $RUN: scaling to $w worker(s) ==="
    docker service scale crop_worker="$w"     # waits until the tasks are running
    sleep 90                                  # let TensorFlow load the models
    ./toolbox.sh burst.py --host http://gateway:8000 --run-id "$RUN" --jobs "$JOBS"
    ./toolbox.sh analyze.py --run-id "$RUN" --burst --wait 900
  done
done
docker service scale crop_worker=4
echo "Speedup S(n) = throughput(n) / throughput(1); efficiency E(n) = S(n) / n  (see results/runs.csv)"
