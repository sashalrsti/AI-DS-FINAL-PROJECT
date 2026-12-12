"""
API gateway (FastAPI). Two replicas run behind Nginx.

  POST /api/diagnose          upload a leaf photo -> returns a job ID immediately (HTTP 202)
  GET  /api/result/{job_id}   poll for the result
  GET  /api/health            used by Docker health checks

The gateway never runs the model. It only:
  1. checks the API key and the upload,
  2. re-encodes the image (this removes EXIF/GPS metadata),
  3. stores the image in MinIO,
  4. inserts a 'queued' job row in the PostgreSQL PRIMARY,
  5. publishes a persistent message to the RabbitMQ queue of that crop,
     with publisher confirms (the broker confirms it has stored the message).

Results are read from the READ REPLICA. If the replica does not show a finished
result yet (replication lag) we read the PRIMARY instead, so a user always sees
their own finished result ("read-your-writes" consistency).
"""
import asyncio
import hmac
import io
import json
import os
import socket
import uuid
from contextlib import asynccontextmanager

import aio_pika
import asyncpg
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from minio import Minio
from PIL import Image, ImageOps, UnidentifiedImageError

CROPS = {"rice", "chili", "tomato"}
MAX_BYTES = 10 * 1024 * 1024
MAX_SIDE = 1024
BUCKET = "leaves"
HOSTNAME = socket.gethostname()   # shows which gateway replica answered


def secret(name, default=None):
    """Read NAME from the environment, or from the file in NAME_FILE (Docker secret)."""
    if os.getenv(f"{name}_FILE"):
        with open(os.environ[f"{name}_FILE"]) as f:
            return f.read().strip()
    return os.getenv(name, default)


DB = dict(user=os.getenv("DB_USER", "crop"), database=os.getenv("DB_NAME", "crop"),
          password=secret("DB_PASSWORD"))
PRIMARY_HOST = os.getenv("DB_PRIMARY_HOST", "db-primary")
REPLICA_HOST = os.getenv("DB_REPLICA_HOST", "db-replica")
PRIMARY_PORT = int(os.getenv("DB_PRIMARY_PORT", "5432"))
REPLICA_PORT = int(os.getenv("DB_REPLICA_PORT", "5432"))
RABBIT_URL = (f"amqp://{os.getenv('RABBITMQ_USER')}:{os.getenv('RABBITMQ_PASSWORD')}"
              f"@{os.getenv('RABBITMQ_HOST', 'rabbitmq')}/")
API_KEY = secret("API_KEY")

state = {}


async def connect_with_retry(make, what, tries=30):
    for i in range(tries):
        try:
            return await make()
        except Exception as e:
            print(f"[gateway] waiting for {what} ({e.__class__.__name__}), try {i + 1}")
            await asyncio.sleep(2)
    raise RuntimeError(f"could not connect to {what}")


async def replica_pool():
    """The replica is optional: if it is down we just use the primary."""
    if state.get("replica") is None:
        try:
            state["replica"] = await asyncpg.create_pool(host=REPLICA_HOST, port=REPLICA_PORT, min_size=1,
                                                         max_size=10, timeout=3, **DB)
        except Exception:
            state["replica"] = None
    return state["replica"]


@asynccontextmanager
async def lifespan(app):
    state["primary"] = await connect_with_retry(
        lambda: asyncpg.create_pool(host=PRIMARY_HOST, port=PRIMARY_PORT, min_size=1, max_size=10, **DB),
        "PostgreSQL primary")
    await replica_pool()
    state["rabbit"] = await connect_with_retry(lambda: aio_pika.connect_robust(RABBIT_URL), "RabbitMQ")
    state["channel"] = await state["rabbit"].channel(publisher_confirms=True)
    for crop in CROPS:
        await state["channel"].declare_queue(f"jobs.{crop}", durable=True)
    minio = Minio(os.getenv("MINIO_ENDPOINT", "minio:9000"),
                  access_key=os.getenv("MINIO_ROOT_USER"),
                  secret_key=os.getenv("MINIO_ROOT_PASSWORD"), secure=False)

    def ensure_bucket():
        if not minio.bucket_exists(BUCKET):
            minio.make_bucket(BUCKET)
    for i in range(30):
        try:
            await run_in_threadpool(ensure_bucket)
            break
        except Exception as e:
            print(f"[gateway] waiting for MinIO ({e.__class__.__name__}), try {i + 1}")
            await asyncio.sleep(2)
    state["minio"] = minio
    print(f"[gateway] {HOSTNAME} ready")
    yield
    await state["rabbit"].close()
    await state["primary"].close()
    if state.get("replica"):
        await state["replica"].close()


app = FastAPI(title="Crop disease gateway", lifespan=lifespan)


@app.middleware("http")
async def served_by(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Served-By"] = HOSTNAME
    return response


def check_key(key):
    if not API_KEY or not key or not hmac.compare_digest(key, API_KEY):
        raise HTTPException(401, "missing or wrong API key")


def clean_image(raw: bytes) -> bytes:
    """Decode, fix rotation, shrink, and re-encode as JPEG (drops all metadata)."""
    try:
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "file is not a readable image")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    out = io.BytesIO()
    im.save(out, "JPEG", quality=90)
    return out.getvalue()


@app.post("/api/diagnose", status_code=202)
async def diagnose(file: UploadFile = File(...), crop: str = Form(...),
                   x_api_key: str = Header(None), x_run_id: str = Header(None)):
    check_key(x_api_key)
    crop = crop.lower().strip()
    if crop not in CROPS:
        raise HTTPException(400, f"crop must be one of {sorted(CROPS)}")
    raw = await file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10 MB")
    jpeg = await run_in_threadpool(clean_image, raw)

    job_id = str(uuid.uuid4())
    key = f"{crop}/{job_id}.jpg"
    await run_in_threadpool(state["minio"].put_object, BUCKET, key,
                            io.BytesIO(jpeg), len(jpeg), content_type="image/jpeg")
    # 1) write the job row on the primary BEFORE publishing, so the worker always finds it.
    #    Writes need the primary: if it is down, refuse the upload clearly (reads still work).
    try:
        await state["primary"].execute(
            "INSERT INTO jobs (job_id, crop, object_key, run_id) VALUES ($1, $2, $3, $4)",
            uuid.UUID(job_id), crop, key, x_run_id)
    except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError):
        raise HTTPException(503, "database unavailable, please retry later")
    # 2) publish a persistent message; with publisher confirms this waits until
    #    RabbitMQ has accepted it
    try:
        await state["channel"].default_exchange.publish(
            aio_pika.Message(json.dumps({"job_id": job_id, "crop": crop, "object_key": key}).encode(),
                             delivery_mode=aio_pika.DeliveryMode.PERSISTENT, message_id=job_id),
            routing_key=f"jobs.{crop}")
    except Exception:
        await state["primary"].execute(
            "UPDATE jobs SET status = 'failed' WHERE job_id = $1", uuid.UUID(job_id))
        raise HTTPException(503, "queue unavailable, please retry")
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/result/{job_id}")
async def result(job_id: str, x_api_key: str = Header(None)):
    check_key(x_api_key)
    try:
        jid = uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(400, "invalid job id")
    query = ("SELECT status, crop, label, confidence, rejected, worker_id, "
             "created_at, completed_at FROM jobs WHERE job_id = $1")
    row, served = None, "replica"
    pool = await replica_pool()
    if pool is not None:
        try:
            row = await pool.fetchrow(query, jid)
        except Exception:
            state["replica"] = None          # replica down: forget the pool, use primary
    if row is None or row["status"] != "done":
        served = "primary"                   # read-your-writes fallback
        row = await state["primary"].fetchrow(query, jid)
    if row is None:
        raise HTTPException(404, "unknown job id")
    data = dict(row)
    for k in ("created_at", "completed_at"):
        data[k] = data[k].isoformat() if data[k] else None
    data["read_from"] = served
    return data


@app.get("/api/health")
async def health():
    """Liveness check: 200 as long as this process can answer.

    It deliberately does NOT fail when the primary database is down: the gateway
    can still serve finished results from the replica, and Docker would otherwise
    restart healthy gateways for nothing. Dependency status is reported in the body.
    """
    deps = {}
    try:
        await asyncio.wait_for(state["primary"].fetchval("SELECT 1"), 2)
        deps["primary"] = "up"
    except Exception:
        deps["primary"] = "down"
    pool = await replica_pool()
    deps["replica"] = "up" if pool is not None else "down"
    deps["rabbitmq"] = "down" if state["channel"].is_closed else "up"
    return {"ok": True, "gateway": HOSTNAME, "dependencies": deps}
