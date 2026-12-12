"""
E6 - replication experiments. Run inside the cluster network with the toolbox.

1) Replication lag (H5):
     ./toolbox.sh replication.py lag --run-id e6_idle_r1 --duration 300
   (start Locust with 50 users from your laptop first for the "under load" runs)

   5 times per second we INSERT a heartbeat row on the PRIMARY and then poll the
   REPLICA every 2 ms until the row is visible:
       lag = time first seen on replica - time the primary confirmed the commit
   Both times come from the SAME clock (this script's), so there is no clock
   synchronisation error between nodes. As a cross-check we also sample
   PostgreSQL's own replay_lag from pg_stat_replication every second.

2) Read availability with the primary down:
     ./toolbox.sh replication.py availability --before     # saves 50 finished job IDs
     docker service scale crop_db-primary=0                # on the manager: stop primary
     ./toolbox.sh replication.py availability              # reads + one write attempt
     docker service scale crop_db-primary=1                # restore

   Expected: reads of finished jobs keep working (served by the replica),
   new uploads fail, because writes need the primary.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import psycopg

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
IDS = RES / "availability_job_ids.json"


def pw():
    return os.getenv("DB_PASSWORD") or Path(os.getenv("DB_PASSWORD_FILE", "/secrets/db_password.txt")).read_text().strip()


def conn(host):
    """host or host:port"""
    h, _, port = host.partition(":")
    return psycopg.connect(host=h, port=int(port or 5432), user="crop", dbname="crop",
                           password=pw(), autocommit=True, connect_timeout=3)


def lag(args):
    primary, replica = conn(args.primary), conn(args.replica)
    lags, samples = [], []
    t_end = time.time() + args.duration
    next_sample = 0.0
    while time.time() < t_end:
        t_loop = time.perf_counter()
        hb_id = primary.execute("INSERT INTO heartbeat DEFAULT VALUES RETURNING id").fetchone()[0]
        t_commit = time.perf_counter()          # autocommit: commit confirmed here
        while True:
            if replica.execute("SELECT 1 FROM heartbeat WHERE id = %s", (hb_id,)).fetchone():
                lags.append(time.perf_counter() - t_commit)
                break
            if time.perf_counter() - t_commit > 30:
                lags.append(float("nan"))
                break
            time.sleep(0.002)
        if time.time() >= next_sample:
            row = primary.execute("SELECT extract(epoch FROM replay_lag) FROM pg_stat_replication").fetchone()
            samples.append(None if row is None or row[0] is None else float(row[0]))
            next_sample = time.time() + 1
        time.sleep(max(0, 1 / args.rate - (time.perf_counter() - t_loop)))

    a = np.array(lags, dtype=float) * 1000
    ok = a[~np.isnan(a)]
    s = [x for x in samples if x is not None]
    r = {"run_id": args.run_id, "heartbeats": len(a), "never_seen": int(np.isnan(a).sum()),
         "lag_ms_p50": round(float(np.median(ok)), 2), "lag_ms_p95": round(float(np.percentile(ok, 95)), 2),
         "lag_ms_max": round(float(ok.max()), 2), "lag_ms_mean": round(float(ok.mean()), 2),
         "share_within_1s": round(float((ok <= 1000).mean()), 4),
         "pg_replay_lag_ms_mean": round(1000 * float(np.mean(s)), 2) if s else None,
         "H5_p95_within_1s": bool(np.percentile(ok, 95) <= 1000)}
    RES.mkdir(exist_ok=True)
    np.savetxt(RES / f"{args.run_id}_lag_ms.csv", a, fmt="%.3f", header="lag_ms", comments="")
    (RES / f"{args.run_id}.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


def availability(args):
    import httpx
    key = os.getenv("API_KEY") or Path(os.getenv("API_KEY_FILE", "/secrets/api_key.txt")).read_text().strip()
    if args.before:
        ids = [str(x[0]) for x in conn(args.replica).execute(
            "SELECT job_id FROM jobs WHERE status = 'done' ORDER BY completed_at DESC LIMIT 50").fetchall()]
        RES.mkdir(exist_ok=True)
        IDS.write_text(json.dumps(ids))
        print(f"saved {len(ids)} finished job IDs to {IDS}. Now stop the primary.")
        return
    ids = json.loads(IDS.read_text())
    h = {"X-API-Key": key}
    ok, served = 0, {}
    with httpx.Client(base_url=args.api, verify=False, timeout=10, headers=h) as c:
        for jid in ids:
            res = c.get(f"/api/result/{jid}")
            if res.status_code == 200:
                ok += 1
                served[res.json()["read_from"]] = served.get(res.json()["read_from"], 0) + 1
        img = next((HERE / "test_images").rglob("*.jpg"))
        try:
            w = c.post("/api/diagnose", data={"crop": img.parent.name},
                       files={"file": ("leaf.jpg", img.read_bytes(), "image/jpeg")}).status_code
        except httpx.HTTPError as e:
            w = f"error: {e.__class__.__name__}"
    r = {"reads_ok": ok, "reads_total": len(ids), "read_from": served, "upload_status": w}
    (RES / "e6_availability.json").write_text(json.dumps(r, indent=2))
    print(json.dumps(r, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lag")
    p.add_argument("--run-id", required=True)
    p.add_argument("--duration", type=float, default=300)
    p.add_argument("--rate", type=float, default=5, help="heartbeats per second")
    p = sub.add_parser("availability")
    p.add_argument("--before", action="store_true")
    p.add_argument("--api", default="http://gateway:8000")
    for sp in sub.choices.values():
        sp.add_argument("--primary", default=os.getenv("DB_HOST", "db-primary"))
        sp.add_argument("--replica", default=os.getenv("DB_REPLICA_HOST", "db-replica"))
    args = ap.parse_args()
    lag(args) if args.cmd == "lag" else availability(args)
