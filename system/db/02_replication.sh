#!/bin/bash
# Runs once, when the PRIMARY database is created for the first time.
# Creates the user the replica connects with, and allows it to stream the WAL
# (write-ahead log) from the primary.
set -e
REPL_PASSWORD="$(cat /run/secrets/repl_password)"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    CREATE ROLE replicator WITH REPLICATION LOGIN PASSWORD '${REPL_PASSWORD}';
EOSQL

# Allow replication connections from the private overlay network, password required.
echo "host replication replicator all scram-sha-256" >> "$PGDATA/pg_hba.conf"
