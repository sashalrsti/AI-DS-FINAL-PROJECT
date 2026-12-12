#!/bin/bash
# E5a - worker failure. Run on a COMPUTE node (Node B or C) while the load test runs.
# Kills one worker container with SIGKILL (no clean shutdown, like a crash).
id=$(docker ps -q -f name=crop_worker | head -1)
[ -n "$id" ] || { echo "no worker container on this node"; exit 1; }
echo "$(date -u +%H:%M:%S) UTC - killing worker container $id"
docker kill --signal KILL "$id"
