#!/bin/bash
# Entrypoint of the READ REPLICA.
#
# First start: the data folder is empty, so we copy the whole primary database
# with pg_basebackup. "-R" writes standby.signal, which makes this server a
# hot standby: it replays the primary's WAL stream continuously
# (asynchronous streaming replication) and accepts read-only queries.
#
# Later starts: the data folder already exists, so PostgreSQL simply starts
# and catches up from where it stopped.
set -e
export PGDATA="${PGDATA:-/var/lib/postgresql/data}"

if [ ! -s "$PGDATA/PG_VERSION" ]; then
    echo "[replica] waiting for the primary..."
    until pg_isready -h db-primary -p 5432 -q; do sleep 2; done

    mkdir -p "$PGDATA"
    chown -R postgres:postgres "$PGDATA"
    chmod 700 "$PGDATA"
    REPL_PASSWORD="$(cat /run/secrets/repl_password)"

    until PGPASSWORD="$REPL_PASSWORD" gosu postgres \
          pg_basebackup -h db-primary -U replicator -D "$PGDATA" -X stream -R -P; do
        echo "[replica] base backup failed, retrying in 5 s"
        rm -rf "${PGDATA:?}"/*
        sleep 5
    done

    # Make sure the connection settings for streaming include the password.
    echo "primary_conninfo = 'host=db-primary port=5432 user=replicator password=${REPL_PASSWORD} application_name=replica1'" \
        >> "$PGDATA/postgresql.auto.conf"
    chown postgres:postgres "$PGDATA/postgresql.auto.conf"
    echo "[replica] base backup done, starting as hot standby"
fi

exec docker-entrypoint.sh postgres
