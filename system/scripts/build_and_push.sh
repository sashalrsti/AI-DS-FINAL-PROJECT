#!/bin/bash
# Builds the gateway and worker images.
#   ./scripts/build_and_push.sh          build only (single laptop)
#   ./scripts/build_and_push.sh push     build and push to Docker Hub (multi-node)
set -e
cd "$(dirname "$0")/.."
set -a; source .env; set +a
ls worker/models/*.keras >/dev/null 2>&1 || { echo "No models in worker/models - run ml/export_for_worker.py first"; exit 1; }
docker build -t "$REGISTRY/crop-gateway:$TAG" gateway
docker build -t "$REGISTRY/crop-worker:$TAG" worker
if [ "$1" = "push" ]; then
  docker push "$REGISTRY/crop-gateway:$TAG"
  docker push "$REGISTRY/crop-worker:$TAG"
fi
