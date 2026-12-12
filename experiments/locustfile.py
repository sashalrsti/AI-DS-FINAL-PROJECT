"""
Load test for E3 (and the background load for E5). Run from YOUR LAPTOP, not
from a cluster node, so the load generator does not steal CPU from the system.

  export API_KEY=$(cat ../system/secrets/api_key.txt)   # or paste the key
  export RUN_ID=e3_u50_r1
  locust -f locustfile.py --headless -u 50 -r 10 -t 5m \
         --host https://<NODE_A_IP> --csv results/e3_u50_r1

Each simulated farmer:
  1. waits 1-3 s ("thinking time"),
  2. uploads a random test image for a random crop,
  3. polls the result every 0.5 s until it is done.
Locust reports two things:
  POST /api/diagnose      upload response time (gateway only)
  E2E diagnose            end-to-end time, upload until the result is available
Every job is tagged with RUN_ID, so analyze.py can read exact server-side times.
"""
import os
import random
import time
from pathlib import Path

import urllib3
from locust import HttpUser, between, events, task

urllib3.disable_warnings()   # the TLS certificate is self-signed

API_KEY = os.environ["API_KEY"]
RUN_ID = os.getenv("RUN_ID", "manual")
IMAGES = {}
for crop_dir in sorted(Path(os.getenv("IMAGES_DIR", "test_images")).iterdir()):
    if crop_dir.is_dir():
        IMAGES[crop_dir.name] = [p.read_bytes() for p in sorted(crop_dir.glob("*.jpg"))]
if not IMAGES:
    raise SystemExit("No test images - run: python pick_test_images.py")


class Farmer(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        self.client.verify = False
        self.client.headers.update({"X-API-Key": API_KEY, "X-Run-Id": RUN_ID})

    @task
    def diagnose(self):
        crop = random.choice(list(IMAGES))
        img = random.choice(IMAGES[crop])
        t0 = time.perf_counter()
        with self.client.post("/api/diagnose", data={"crop": crop},
                              files={"file": ("leaf.jpg", img, "image/jpeg")},
                              catch_response=True) as r:
            if r.status_code != 202:
                r.failure(f"upload failed: {r.status_code}")
                return
            job_id = r.json()["job_id"]
        error = None
        while True:
            time.sleep(0.5)
            res = self.client.get(f"/api/result/{job_id}", name="/api/result/[id]")
            if res.status_code == 200 and res.json()["status"] in ("done", "failed"):
                if res.json()["status"] == "failed":
                    error = RuntimeError("job failed")
                break
            if time.perf_counter() - t0 > 60:
                error = TimeoutError("no result after 60 s")
                break
        events.request.fire(request_type="E2E", name="diagnose", context={},
                            response_time=1000 * (time.perf_counter() - t0),
                            response_length=0, exception=error)
