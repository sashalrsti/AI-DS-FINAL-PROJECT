#!/bin/bash
# E3 - load test. Run on YOUR LAPTOP (needs: pip install locust).
#   ./run_e3.sh https://<NODE_A_IP>
# 4 user levels x 3 repetitions x 5 minutes = about 1 hour.
# Then on Node A:  for each run id printed below:  ./toolbox.sh analyze.py --run-id <id> --skip 60
set -e
HOST="$1"; [ -n "$HOST" ] || { echo "usage: ./run_e3.sh https://<NODE_A_IP>"; exit 1; }
export API_KEY="${API_KEY:?set API_KEY first: export API_KEY=<the key>}"
mkdir -p results
for rep in 1 2 3; do
  for users in 10 25 50 100; do
    export RUN_ID="e3_u${users}_r${rep}"
    echo "=== $RUN_ID ==="
    locust -f locustfile.py --headless -u "$users" -r 10 -t 5m --host "$HOST" \
           --csv "results/$RUN_ID" --only-summary
    sleep 30   # let the queue drain between runs
  done
done
echo "Done. Analyse each run on Node A with: ./toolbox.sh analyze.py --run-id <RUN_ID> --skip 60"
