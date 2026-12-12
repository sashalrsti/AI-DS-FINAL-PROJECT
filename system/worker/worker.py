"""
Inference worker. Several copies run, spread over the compute nodes.

Loop:
  1. take ONE job from a RabbitMQ queue (prefetch = 1 -> fair dispatch: a busy
     worker is not given a second job while another worker is idle)
  2. record an attempt in job_attempts (lets us count duplicate processing)
  3. download the image from MinIO, run the crop's model
  4. write the result to the PostgreSQL PRIMARY with an IDEMPOTENT update:
     "... WHERE job_id = X AND status <> 'done'"
     so processing the same job twice can never create a second or different result
  5. only THEN acknowledge the message

Because of step 5, if this worker (or its whole node) dies before acknowledging,
RabbitMQ notices the lost connection and gives the job to another worker:
at-least-once delivery. Step 4 turns that into exactly-once results.

A poison job (one that keeps failing) is marked 'failed' after 3 attempts so it
cannot block the queue forever.
"""
import io
import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import pika
import psycopg
from minio import Minio
from PIL import Image

THREADS = int(os.getenv("WORKER_THREADS", "1"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf   # noqa: E402  (import after setting log level)
import keras              # noqa: E402

# One worker = THREADS CPU cores. Without this, every TensorFlow process tries to
# use all cores of the node and the workers fight each other, which would make
# the scaling experiment meaningless.
tf.config.threading.set_intra_op_parallelism_threads(THREADS)
tf.config.threading.set_inter_op_parallelism_threads(1)

WORKER_ID = os.getenv("WORKER_ID") or socket.gethostname()
MODEL_DIR = Path(os.getenv("MODEL_DIR", "/app/models"))
ALIVE = Path("/tmp/alive")
MAX_ATTEMPTS = 3
IMG = 224


def secret(name, default=None):
    if os.getenv(f"{name}_FILE"):
        return Path(os.environ[f"{name}_FILE"]).read_text().strip()
    return os.getenv(name, default)


def log(**kv):
    print(json.dumps({"worker": WORKER_ID, "t": round(time.time(), 3), **kv}), flush=True)


# ------------------------------------------------------------------ models
MODELS = {}
for meta_path in sorted(MODEL_DIR.glob("*.json")):
    crop = meta_path.stem
    meta = json.loads(meta_path.read_text())
    model = keras.models.load_model(MODEL_DIR / f"{crop}.keras")
    model(np.zeros((1, IMG, IMG, 3), np.float32), training=False)   # warm-up
    MODELS[crop] = (model, meta)
    log(event="model_loaded", crop=crop, source=meta.get("source"), tau=meta["tau"])
if not MODELS:
    raise SystemExit(f"No models found in {MODEL_DIR}. Run ml/export_for_worker.py first.")


# ------------------------------------------------------------------ connections
def db_connect():
    while True:
        try:
            return psycopg.connect(host=os.getenv("DB_PRIMARY_HOST", "db-primary"),
                                   port=int(os.getenv("DB_PRIMARY_PORT", "5432")),
                                   user=os.getenv("DB_USER", "crop"),
                                   dbname=os.getenv("DB_NAME", "crop"),
                                   password=secret("DB_PASSWORD"), connect_timeout=5,
                                   autocommit=True)  # each db.transaction() block commits on its own
        except psycopg.OperationalError as e:
            log(event="waiting_for_db", error=str(e)[:80])
            time.sleep(2)


minio = Minio(os.getenv("MINIO_ENDPOINT", "minio:9000"),
              access_key=os.getenv("MINIO_ROOT_USER"),
              secret_key=os.getenv("MINIO_ROOT_PASSWORD"), secure=False)
db = db_connect()


def with_db(fn):
    """Run fn(connection) in one transaction; reconnect once if the connection dropped."""
    global db
    for attempt in (1, 2):
        try:
            with db.transaction():
                return fn(db)
        except psycopg.OperationalError:
            if attempt == 2:
                raise
            db = db_connect()


# ------------------------------------------------------------------ job handling
def predict(crop, jpeg_bytes):
    model, meta = MODELS[crop]
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    x = np.asarray(im, dtype=np.float32)[None]      # raw 0-255 pixels; scaling is inside the model
    t0 = time.perf_counter()
    probs = model(x, training=False).numpy()[0]
    infer_ms = 1000 * (time.perf_counter() - t0)
    k = int(probs.argmax())
    conf = float(probs[k])
    return meta["class_names"][k], conf, conf < meta["tau"], infer_ms


def handle(ch, method, body):
    t0 = time.perf_counter()
    job = json.loads(body)
    job_id, crop = job["job_id"], job["crop"]

    def record_attempt(c):
        c.execute("INSERT INTO job_attempts (job_id, worker_id) VALUES (%s, %s)",
                  (job_id, WORKER_ID))
        return c.execute("SELECT count(*) FROM job_attempts WHERE job_id = %s",
                         (job_id,)).fetchone()[0]

    attempts = with_db(record_attempt)
    try:
        if crop not in MODELS:
            raise ValueError(f"no model for crop {crop}")
        resp = minio.get_object("leaves", job["object_key"])
        try:
            data = resp.read()
        finally:
            resp.close()
            resp.release_conn()
        label, conf, rejected, infer_ms = predict(crop, data)
        updated = with_db(lambda c: c.execute(
            """UPDATE jobs SET status = 'done', label = %s, confidence = %s, rejected = %s,
                   worker_id = %s, infer_ms = %s, completed_at = now()
               WHERE job_id = %s AND status <> 'done'""",
            (label, conf, rejected, WORKER_ID, infer_ms, job_id)).rowcount)
        # Acknowledge ONLY after the result is committed.
        ch.basic_ack(method.delivery_tag)
        log(event="done", job=job_id, crop=crop, label=label, conf=round(conf, 3),
            rejected=rejected, infer_ms=round(infer_ms, 1),
            total_ms=round(1000 * (time.perf_counter() - t0), 1),
            attempt=attempts, duplicate=(updated == 0))
    except Exception as e:
        if attempts >= MAX_ATTEMPTS:
            with_db(lambda c: c.execute(
                "UPDATE jobs SET status = 'failed', worker_id = %s, completed_at = now() "
                "WHERE job_id = %s AND status <> 'done'", (WORKER_ID, job_id)))
            ch.basic_ack(method.delivery_tag)
            log(event="failed", job=job_id, error=str(e)[:200], attempt=attempts)
        else:
            time.sleep(1)
            ch.basic_nack(method.delivery_tag, requeue=True)
            log(event="retry", job=job_id, error=str(e)[:200], attempt=attempts)


def main():
    params = pika.ConnectionParameters(
        host=os.getenv("RABBITMQ_HOST", "rabbitmq"),
        credentials=pika.PlainCredentials(os.getenv("RABBITMQ_USER"), os.getenv("RABBITMQ_PASSWORD")),
        # Heartbeats every 10 s: if this worker's node disappears, RabbitMQ notices
        # within about 2 missed heartbeats (~20 s) and redelivers its unacked job.
        heartbeat=int(os.getenv("RABBIT_HEARTBEAT", "10")), blocked_connection_timeout=60)
    while True:
        try:
            conn = pika.BlockingConnection(params)
            ch = conn.channel()
            ch.basic_qos(prefetch_count=1)
            for crop in MODELS:
                q = f"jobs.{crop}"
                ch.queue_declare(q, durable=True)
                ch.basic_consume(q, lambda c, m, p, b: handle(c, m, b), auto_ack=False)
            log(event="consuming", queues=[f"jobs.{c}" for c in MODELS], threads=THREADS)
            while True:
                conn.process_data_events(time_limit=5)   # handles messages + heartbeats
                ALIVE.touch()                             # for the Docker health check
        except (pika.exceptions.AMQPConnectionError, pika.exceptions.ChannelClosedByBroker,
                pika.exceptions.StreamLostError) as e:
            log(event="rabbit_reconnect", error=str(e)[:80])
            time.sleep(2)


if __name__ == "__main__":
    main()
