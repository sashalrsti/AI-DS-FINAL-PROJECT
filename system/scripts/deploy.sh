#!/bin/bash
# Deploys (or updates) the stack. Run on the Swarm MANAGER (Node A), in system/.
set -e
cd "$(dirname "$0")/.."
[ -f .env ] || { echo "Missing .env - run: cp .env.example .env  (then edit it)"; exit 1; }
[ -f secrets/api_key.txt ] || { echo "Missing secrets - run: ./scripts/make_secrets.sh <Node A IP>"; exit 1; }
set -a; source .env; set +a          # docker stack deploy does NOT read .env by itself
docker stack deploy -c docker-stack.yml --with-registry-auth crop
echo
echo "Deployed. Watch the services start with:   docker service ls"
