"""
Burst sender for E4 (scaling). Submits N jobs as fast as possible so the queue
is always full and every worker is busy (utilisation > 1). Throughput is then
limited only by the workers, which is what E4 measures.

  python burst.py --host https://<NODE_A_IP> --run-id e4_w2_r1 --jobs 600

Afterwards:  ./toolbox.sh analyze.py --run-id e4_w2_r1
"""
import argparse
import asyncio
import os
import random
import time
from pathlib import Path

import httpx


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--jobs", type=int, default=600)
    ap.add_argument("--concurrency", type=int, default=20)
    ap.add_argument("--images", default="test_images")
    args = ap.parse_args()

    images = [(d.name, p.read_bytes()) for d in Path(args.images).iterdir() if d.is_dir()
              for p in d.glob("*.jpg")]
    headers = {"X-API-Key": os.environ["API_KEY"], "X-Run-Id": args.run_id}
    sem = asyncio.Semaphore(args.concurrency)
    ok = 0

    async with httpx.AsyncClient(base_url=args.host, verify=False, timeout=30, headers=headers) as client:
        async def send(i):
            nonlocal ok
            crop, img = random.Random(i).choice(images)   # same sequence in every run
            async with sem:
                r = await client.post("/api/diagnose", data={"crop": crop},
                                      files={"file": ("leaf.jpg", img, "image/jpeg")})
                ok += r.status_code == 202

        t0 = time.time()
        await asyncio.gather(*(send(i) for i in range(args.jobs)))
    print(f"submitted {ok}/{args.jobs} jobs in {time.time() - t0:.1f} s (run id {args.run_id})")


if __name__ == "__main__":
    asyncio.run(main())
