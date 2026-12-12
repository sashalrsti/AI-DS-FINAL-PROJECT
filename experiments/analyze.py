"""
Analyses one experiment run from the database (exact server-side timestamps).
Run it inside the cluster network with the toolbox:

  ./toolbox.sh analyze.py --run-id e3_u50_r1 --skip 60      # E3: drop 1st minute (warm-up)
  ./toolbox.sh analyze.py --run-id e4_w4_r1 --burst          # E4: saturated throughput
  ./toolbox.sh analyze.py --run-id e5_worker_r1 --fail-at 120   # E5: failure 120 s after start

Reports, for jobs tagged with the run id:
  - submitted / done / failed / lost (still queued) jobs, and the job loss rate
  - jobs processed more than once (from job_attempts) - at-least-once delivery
  - latency = completed_at - created_at, both set by the PRIMARY's clock,
    so no cross-node clock error (median, 95th percentile, mean)
  - throughput (completed jobs per second)
  - Little's Law check: predicted L = lambda * W versus the measured average
    number of jobs in the system
  - per-worker job counts
  - E5: throughput timeline and recovery time (first moment after the failure
    when the 10-second throughput is back to >= 90% of the pre-failure level)

Writes results/<run_id>.json, appends a row to results/runs.csv and saves
results/<run_id>_timeline.png
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def connect():
    pw = os.getenv("DB_PASSWORD") or Path(os.getenv("DB_PASSWORD_FILE", "/secrets/db_password.txt")).read_text().strip()
    return psycopg.connect(host=os.getenv("DB_HOST", "db-primary"), port=int(os.getenv("DB_PORT", "5432")),
                           user="crop", dbname="crop", password=pw)


def query(conn, sql, *params):
    cur = conn.execute(sql, params)
    df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for col in ("created_at", "completed_at"):
        if col in df:
            df[col] = pd.to_datetime(df[col], utc=True)
    for col in ("infer_ms", "n"):
        if col in df:
            df[col] = pd.to_numeric(df[col])
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--skip", type=float, default=0, help="seconds of warm-up to exclude")
    ap.add_argument("--burst", action="store_true", help="E4: measure saturated throughput")
    ap.add_argument("--fail-at", type=float, help="E5: seconds after the first job when the failure was injected")
    ap.add_argument("--fail-utc", help="E5: UTC time printed by kill_worker.sh / partition_node.sh, e.g. 10:42:07")
    ap.add_argument("--wait", type=float, default=120,
                    help="wait up to this many seconds for queued jobs to finish first")
    args = ap.parse_args()

    # Let the queue drain before measuring, so "lost" really means lost.
    deadline = time.time() + args.wait
    with connect() as conn:
        while time.time() < deadline:
            q = conn.execute("SELECT count(*) FROM jobs WHERE run_id = %s AND status = 'queued'",
                             (args.run_id,)).fetchone()[0]
            if q == 0:
                break
            print(f"waiting for {q} queued jobs to finish...")
            time.sleep(5)

    with connect() as conn:
        jobs = query(conn, "SELECT job_id, status, worker_id, infer_ms, created_at, completed_at "
                           "FROM jobs WHERE run_id = %s", args.run_id)
        att = query(conn, "SELECT a.job_id, count(*) AS n FROM job_attempts a JOIN jobs j USING (job_id) "
                          "WHERE j.run_id = %s GROUP BY a.job_id", args.run_id)
    if jobs.empty:
        raise SystemExit(f"No jobs with run id {args.run_id}")

    t0 = jobs.created_at.min()
    if args.fail_utc:   # convert the printed UTC clock time into seconds since the first job
        h, m, sec = (int(x) for x in args.fail_utc.split(":"))
        fail = t0.replace(hour=h, minute=m, second=sec, microsecond=0)
        args.fail_at = (fail - t0).total_seconds()
        print(f"failure injected {args.fail_at:.1f} s after the first job")
    jobs["c"] = (jobs.created_at - t0).dt.total_seconds()
    jobs["d"] = (jobs.completed_at - t0).dt.total_seconds()
    jobs["latency"] = jobs.d - jobs.c
    done = jobs[jobs.status == "done"]

    r = {"run_id": args.run_id,
         "submitted": len(jobs),
         "done": int((jobs.status == "done").sum()),
         "failed": int((jobs.status == "failed").sum()),
         "lost_still_queued": int((jobs.status == "queued").sum())}
    r["loss_rate"] = (r["submitted"] - r["done"]) / r["submitted"]
    r["jobs_processed_more_than_once"] = int((att.n > 1).sum())
    r["extra_attempts"] = int((att.n - 1).clip(lower=0).sum())
    r["per_worker"] = done.worker_id.value_counts().sort_index().to_dict()
    r["mean_infer_ms"] = round(float(done.infer_ms.mean()), 1)

    if args.burst:
        # Saturated throughput: completions between the 10th and 90th percentile
        # completion time (ignores the ramp-up and the tail of the run).
        q10, q90 = np.percentile(done.d, [10, 90])
        r["throughput_jobs_per_s"] = round(0.8 * len(done) / (q90 - q10), 3)
    else:
        end = jobs.c.max()
        win = jobs[(jobs.c >= args.skip) & (jobs.c <= end)]
        wdone = win[win.status == "done"]
        length = end - args.skip
        r["window_s"] = round(length, 1)
        r["latency_p50_s"] = round(float(wdone.latency.median()), 3)
        r["latency_p95_s"] = round(float(wdone.latency.quantile(0.95)), 3)
        r["latency_mean_s"] = round(float(wdone.latency.mean()), 3)
        completions = done[(done.d >= args.skip) & (done.d <= end)]
        r["throughput_jobs_per_s"] = round(len(completions) / length, 3)
        # Little's Law: L = lambda * W
        lam = len(win) / length
        r["arrival_rate_per_s"] = round(lam, 3)
        r["littles_law_predicted_L"] = round(lam * float(wdone.latency.mean()), 2)
        grid = np.arange(args.skip, end, 0.5)
        in_system = [((jobs.c <= t) & ((jobs.d > t) | jobs.d.isna())).sum() for t in grid]
        r["measured_avg_jobs_in_system"] = round(float(np.mean(in_system)), 2)

    # Throughput timeline (completions per second, 10-s rolling mean)
    sec = np.floor(done.d).astype(int).value_counts().sort_index()
    tl = sec.reindex(range(0, int(done.d.max()) + 1), fill_value=0)
    roll = tl.rolling(10, min_periods=1).mean()
    if args.fail_at is not None:
        before = tl[(tl.index >= max(args.skip, args.fail_at - 60)) & (tl.index < args.fail_at)].mean()
        after = roll[roll.index > args.fail_at + 5]
        back = after[after >= 0.9 * before]
        r["pre_failure_throughput"] = round(float(before), 3)
        r["min_throughput_after_failure"] = round(float(after.min()), 3) if len(after) else None
        r["recovery_time_s"] = round(float(back.index[0] - args.fail_at), 1) if len(back) else None

    RES.mkdir(exist_ok=True)
    (RES / f"{args.run_id}.json").write_text(json.dumps(r, indent=2, default=str))
    flat = {k: v for k, v in r.items() if k != "per_worker"}
    runs = RES / "runs.csv"
    rows = []
    if runs.exists():
        with open(runs) as f:
            rows = [x for x in csv.DictReader(f) if x["run_id"] != args.run_id]
    rows.append(flat)
    keys = list(dict.fromkeys(k for x in rows for k in x))
    with open(runs, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.bar(tl.index, tl.values, width=1, color="#b0c4de", label="completed per second")
        ax.plot(roll.index, roll.values, color="#1f4e79", label="10-s rolling mean")
        if args.fail_at is not None:
            ax.axvline(args.fail_at, color="#c0392b", ls="--", label="failure injected")
        ax.set_xlabel("seconds since first job")
        ax.set_ylabel("jobs / s")
        ax.set_title(args.run_id)
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(RES / f"{args.run_id}_timeline.png", dpi=150)
    except ImportError:
        pass

    print(json.dumps(r, indent=2, default=str))


if __name__ == "__main__":
    main()
