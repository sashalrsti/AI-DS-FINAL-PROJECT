#!/bin/bash
# Runs an experiments/ script INSIDE the cluster's private network (on Node A),
# so it can reach db-primary, db-replica and the gateways directly.
#   ./toolbox.sh analyze.py --run-id e3_u50_r1 --skip 60
#   ./toolbox.sh burst.py --host http://gateway:8000 --run-id e4_w2_r1
set -e
cd "$(dirname "$0")"
docker image inspect crop-toolbox >/dev/null 2>&1 || docker build -q -t crop-toolbox -f Dockerfile.toolbox .
TTY=$([ -t 0 ] && echo "-it")
docker run --rm $TTY --network crop_backend \
  -v "$PWD":/w -v "$PWD/../system/secrets":/secrets:ro \
  -e DB_PASSWORD_FILE=/secrets/db_password.txt -e API_KEY_FILE=/secrets/api_key.txt \
  -e API_KEY="$(cat ../system/secrets/api_key.txt)" \
  crop-toolbox python "$@"
