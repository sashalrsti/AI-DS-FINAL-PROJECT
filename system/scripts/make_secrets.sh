#!/bin/bash
# Creates the Docker secrets (random passwords, API key, self-signed TLS certificate).
#   ./scripts/make_secrets.sh <public IP or hostname of Node A>
# Example: ./scripts/make_secrets.sh 54.12.34.56        (AWS)
#          ./scripts/make_secrets.sh localhost          (single laptop)
set -e
cd "$(dirname "$0")/.."
HOST="${1:-localhost}"
mkdir -p secrets
rand() { openssl rand -hex 24; }
[ -f secrets/db_password.txt ]   || rand > secrets/db_password.txt
[ -f secrets/repl_password.txt ] || rand > secrets/repl_password.txt
[ -f secrets/api_key.txt ]       || rand > secrets/api_key.txt

if [[ "$HOST" =~ ^[0-9.]+$ ]]; then SAN="IP:$HOST"; else SAN="DNS:$HOST"; fi
openssl req -x509 -nodes -newkey rsa:2048 -days 365 \
  -keyout secrets/tls.key -out secrets/tls.crt \
  -subj "/CN=$HOST" -addext "subjectAltName=$SAN" 2>/dev/null
chmod 600 secrets/*
echo "Secrets written to system/secrets/"
echo "API key (used by Nginx and the experiment scripts; the web page does not need it):"
cat secrets/api_key.txt
