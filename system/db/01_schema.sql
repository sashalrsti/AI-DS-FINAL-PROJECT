-- Runs once, when the PRIMARY database is created for the first time.
-- The replica copies everything (including these tables) from the primary.

-- One row per diagnosis request.
CREATE TABLE jobs (
    job_id        UUID PRIMARY KEY,          -- globally unique ID made by the gateway
    crop          TEXT NOT NULL,
    object_key    TEXT NOT NULL,             -- where the image is stored in MinIO
    run_id        TEXT,                      -- experiment run tag (X-Run-Id header)
    status        TEXT NOT NULL DEFAULT 'queued',   -- queued | done | failed
    label         TEXT,
    confidence    REAL,
    rejected      BOOLEAN,                   -- true = confidence below tau
    worker_id     TEXT,                      -- which worker produced the result
    infer_ms      REAL,                      -- model inference time in the worker
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),   -- set on the primary
    completed_at  TIMESTAMPTZ                            -- set on the primary
);
CREATE INDEX jobs_run_id ON jobs (run_id);

-- One row every time a worker STARTS processing a job.
-- More than one row for a job = it was processed more than once
-- (at-least-once delivery after a failure). Used in experiment E5.
CREATE TABLE job_attempts (
    id          BIGSERIAL PRIMARY KEY,
    job_id      UUID NOT NULL,
    worker_id   TEXT NOT NULL,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX job_attempts_job ON job_attempts (job_id);

-- Used only by the replication lag experiment (E6).
CREATE TABLE heartbeat (
    id       BIGSERIAL PRIMARY KEY,
    sent_at  TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
