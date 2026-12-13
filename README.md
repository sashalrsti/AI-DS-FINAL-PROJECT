# From Lab to Field: A Scalable Distributed Web System for Rice, Chili and Tomato Leaf Disease Detection Using CNNs

Final project for **Distributed Systems** and **Artificial Intelligence**, BINUS University International.
Anastasia Larasati.

A farmer uploads a photo of a rice, chili or tomato leaf and gets a first diagnosis in a few seconds.
Behind the web page, uploads go through a load-balanced gateway into a message queue. Several workers run
the CNN models, and results are stored in a replicated database, so the system keeps working when parts fail.

| Part | Where | What it covers |
|---|---|---|
| **Artificial Intelligence** | [`ml/`](ml) | Data preparation, MobileNetV2 vs. scratch CNN (E1), lab and field evaluation (E2), robustness (E2b), statistics (H1, H2), [Colab notebook](ml/colab_pipeline.ipynb) |
| **Distributed Systems** | [`system/`](system) | Docker Swarm stack: Nginx (HTTPS), 2 FastAPI gateways, RabbitMQ, 4 TensorFlow workers, MinIO, PostgreSQL primary + streaming replica |
| | [`experiments/`](experiments) | Load test (E3), scaling (E4), worker failure (E5), replication lag and availability (E6), analysis (H3–H5) |

**Datasets, all 18 trained models and the full results:** [Google Drive](https://drive.google.com/drive/folders/1v4vs2xOWUt8m25xu-RZ00jLaK50zhYeh?usp=sharing).
The datasets are public (Mendeley, PlantVillage, PlantDoc) and the notebook downloads them itself.
The 3 deployed models are also in this repo, in `system/worker/models/`.

A detailed step-by-step build guide is in [GUIDE.md](GUIDE.md).

---

## Part 1: Artificial Intelligence

### Data
| Crop | Training source (lab photos) | Classes | Train / Val / Test | Cross-source field set |
|---|---|---|---|---|
| Rice | RiceyLeafDisease, original images only | 8 | 1,212 / 247 / 242 | RiceLeafBD, 1,030 images, 3 shared classes |
| Chili | Chilli Leaf Disease Image Dataset | 6 | 2,137 / 426 / 437 | Bangladesh smartphone set, 1,168 images, 3 shared classes |
| Tomato | PlantVillage (colour) | 10 | 3,480 / 696 / 697 | PlantDoc, 744 images |

Images are resized to 224×224 and capped at 500 per class. Near-duplicate photos are grouped with a perceptual
hash and split with StratifiedGroupKFold, so copies of the same leaf never appear in both training and test.

### Models
- **MobileNetV2** (ImageNet weights): the classifier head is trained first, then the last 30 layers are fine-tuned.
  BatchNorm layers stay frozen during fine-tuning. Without this, the model scored about 0.96 on training images
  in training mode but only about 0.76 on the same images in test mode.
- **Scratch CNN:** 4 convolution blocks with BatchNorm, trained from random weights.
- Both models have augmentation and scaling inside the model, use class-weighted loss and early stopping,
  and train for at most 15 epochs with 3 seeds each.
- **Rejection:** if the top confidence is below τ (the 10th percentile of validation confidence), the system
  answers "not sure" instead of guessing.

### Results ([full tables](ml/results/stats_summary.md))
| Crop | MobileNetV2 macro-F1 | Scratch CNN macro-F1 | MobileNetV2 lab → field | Scratch lab → field |
|---|---|---|---|---|
| Chili | 0.960 ± 0.013 | 0.826 ± 0.021 | 0.961 → 0.471 | 0.826 → 0.248 |
| Rice | 0.731 ± 0.027 | 0.587 ± 0.028 | 0.841 → 0.410 | 0.727 → 0.250 |
| Tomato | 0.904 ± 0.009 | 0.787 ± 0.042 | 0.917 → 0.157 | 0.825 → 0.146 |

Mean ± standard deviation over 3 seeds. The lab → field columns use only the classes shared with the field set.

| Hypothesis | Result |
|---|---|
| **H1** MobileNetV2 beats the scratch CNN in macro-F1, with less training time | **Supported.** Significant in all 9 McNemar tests (crop × seed); Wilcoxon p = 0.002. Training takes 1.9 vs 5.7 min. Trade-off: about 280 vs 130 ms per image on CPU. |
| **H2** Macro-F1 drops on field images, and less for MobileNetV2 | **Partly supported.** The drop is significant for every crop and model (all bootstrap CIs above 0). It is smaller for MobileNetV2 on chili and rice, but not on tomato, where both models fail on PlantDoc. |

Robustness test ([`robustness.csv`](ml/results/robustness.csv)): noise and blur hurt the models most.
Confusion matrices are in [`ml/results/figures/`](ml/results/figures).

**Deployed models**, chosen by median field macro-F1 rather than lab accuracy:
`chili_mobilenet_s3` (τ = 0.956), `rice_mobilenet_s1` (τ = 0.445) and `tomato_mobilenet_s3` (τ = 0.687).

**To reproduce:** open [`ml/colab_pipeline.ipynb`](ml/colab_pipeline.ipynb) in Google Colab with a T4 GPU and run the cells in order (about 1.5–2 hours).

---

## Part 2: Distributed Systems

### Architecture
```
Browser ──HTTPS──> Nginx ──> Gateway ×2 (FastAPI) ──> RabbitMQ (queue per crop) ──> Worker ×4 (TensorFlow)
                     │             │                                                    │
                     │             ├── MinIO (uploaded photos) <────────────────────────┤
                     │             └── PostgreSQL primary ──streaming replication──> replica
                     └── static web page
```
- **Asynchronous jobs:** the gateway stores the photo in MinIO, records the job in PostgreSQL, publishes it to
  RabbitMQ (durable queue, publisher confirms) and immediately returns a job ID. The page then polls for the result.
- **At-least-once delivery:** a worker takes one job at a time (prefetch 1) and acknowledges it only after the result is
  committed. If a worker dies, RabbitMQ redelivers its job to another worker. An idempotent update
  (`WHERE status <> 'done'`) makes a duplicate harmless, and a `job_attempts` table counts duplicates.
- **Replication:** results are read from the streaming replica, falling back to the primary when the replica
  doesn't have the result yet (read-your-writes). If the primary is down, finished results can still be read
  from the replica, and new uploads get a clean 503 error.
- **Security:** HTTPS (TLS 1.2/1.3). Database passwords and the API key are Docker secrets, and the API key is
  attached by Nginx, never sent to the browser.
- **Health checks and restarts:** Docker Swarm restarts failed containers. The gateway health check is a liveness
  check, so it stays healthy while the primary database is down.

### Results ([full tables](experiments/results/ds_summary.md))
**E3, load test** (Locust, 5 minutes per level, 0 jobs lost):

| Users | Throughput (jobs/s) | p50 latency | p95 latency | Little's Law L: predicted / measured |
|---|---|---|---|---|
| 10 | 3.84 | 0.15 s | 0.37 s | 0.68 / 0.67 |
| 25 | 6.89 | 0.34 s | 4.57 s | 6.16 / 6.23 |
| 50 | 11.44 | 1.23 s | 4.08 s | 18.06 / 17.72 |

**E4, scaling** (300-job burst after a 90 s warm-up):

| Workers | Throughput (jobs/s) | Speedup | Efficiency |
|---|---|---|---|
| 1 | 10.93 | 1.00 | 1.00 |
| 2 | 9.28 | 0.85 | 0.42 |
| 4 | 7.80 | 0.71 | 0.18 |

**E5, worker killed under load:**

| Run | Load | Jobs | Lost | Processed twice | Recovery |
|---|---|---|---|---|---|
| 1 | 25 users | 971 | 0 | 0 | 5.9 s |
| 2 | 50 users | 1,471 | 0 | 1 (redelivered, absorbed by the idempotent update) | 50.6 s |

**E6, replication lag:** p95 4.1 ms when idle and 29.4 ms under load (max 97 ms). With the primary stopped,
50 of 50 result reads were served by the replica, and uploads returned 503.

| Hypothesis | Result |
|---|---|
| **H3** Parallel efficiency ≥ 0.7 at 4 workers | **Not supported.** All workers ran on one laptop, so they compete for the same CPU cores and each inference gets slower (110 ms → 493 ms). Real speedup needs workers on separate machines. |
| **H4** No job lost when a worker fails; recovery ≤ 60 s | **Supported.** 0 jobs lost in both runs; worst recovery 50.6 s. |
| **H5** 95th-percentile replication lag ≤ 1 s | **Supported.** Worst p95 29.4 ms. |

### Running it (single machine, Docker Desktop)
Requirements: Docker Desktop (give it at least 8 GB of memory in its settings), OpenSSL and about 10 GB of free disk. It runs on Apple Silicon and on Intel/AMD machines.

Run the commands one line at a time. First create the settings file:
```bash
cd system
cp .env.example .env
```
Open `.env` in a text editor and change the RabbitMQ and MinIO passwords. Then:
```bash
./scripts/make_secrets.sh localhost
docker swarm init
docker node update --label-add front=true --label-add compute=true --label-add replica=true $(docker node ls -q)
./scripts/build_and_push.sh
./scripts/deploy.sh
docker service ls
```
`make_secrets.sh` creates random database passwords, the API key and a self-signed TLS certificate in `system/secrets/` (never committed). The first build takes 5–15 minutes because of TensorFlow. After deploying, wait about 2 minutes until every service shows its full number of replicas (for example `2/2` and `4/4`), then open https://localhost. The page needs no key: Nginx attaches the API key to every request it forwards.

**Avoiding the browser warning (optional).** The self-signed certificate makes the browser show a warning. To make your own machine trust the site, create the certificate with [mkcert](https://github.com/FiloSottile/mkcert) **before** running `./scripts/deploy.sh`:
```bash
mkcert -install
mkcert -cert-file secrets/tls.crt -key-file secrets/tls.key localhost 127.0.0.1 ::1
```
If the stack is already running, remove it with `docker stack rm crop` and deploy again, because Docker secrets cannot change while the stack runs. A public deployment would use a Let's Encrypt certificate on a real domain instead.

**Stopping:** `docker stack rm crop` stops everything; the database data stays in Docker volumes.

How to run the experiments is described in [GUIDE.md](GUIDE.md).

### Limitations
- Everything ran on one laptop (Apple M2), so the scaling experiment measures CPU contention, not true distribution.
- "Field" performance is measured on public field datasets from other sources, not on our own field photos.
- The web page has no rate limiting; a public deployment would need it.
