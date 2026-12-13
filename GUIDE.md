# Build Guide — From Lab to Field: Distributed Crop Disease Detection

This guide takes you from an empty laptop to finished results for every
hypothesis (H1–H5). Follow the phases in order. Each phase says **who** does
it, **what to run**, **what you should see**, and a **checkpoint**: questions
you must be able to answer before moving on. Your lecturer will ask them in
the Q&A.

> **About the code.** This repository was scaffolded with AI help, which your
> course allows for code scaffolding. The course also requires that the
> *design, architectural decisions and analysis* are understood and defended
> by your group. So read every file before you run it, change anything you'd
> do differently, write the report in your own words, and declare the AI help
> as your course requires.

---

## 0. The big picture

```
 Laptop / phone                 NODE A (front + data)                 NODES B, C (compute)
 ─────────────                  ─────────────────────                 ────────────────────
 browser / Locust ──HTTPS──▶ Nginx ──▶ Gateway x2 ──▶ RabbitMQ ──────▶ Worker x4 (CNN models)
                                          │   │                          │  │
                                          │   └──▶ MinIO (images) ◀──────┘  │
                                          └──────▶ PostgreSQL PRIMARY ◀─────┘ (results)
                                                        │ streaming replication
                                                        ▼
                                          PostgreSQL REPLICA (Node B) ◀── result reads
```

### What is in the repository

| Folder | What it is | Who |
|---|---|---|
| `ml/` | Data preparation, training, evaluation, robustness, statistics (runs in Google Colab) | AI lead |
| `ml/colab_pipeline.ipynb` | The whole AI pipeline as a notebook, cell by cell | AI lead |
| `system/` | Gateway, worker, database, Nginx, web page, Docker Swarm stack | DS lead |
| `experiments/` | Load test, burst test, failure injection, replication tests, analysis | Both |

### Who does what, and when

The two halves run **in parallel**. The DS lead does not wait for the real
models: the notebook makes 2-epoch *placeholder* models in the first hour.

| Week | AI lead (Member 1) | DS lead (Member 2) |
|---|---|---|
| 1 | Phase 0, Phase 1 (data), placeholder models | Phase 0, Phase 4 (system on one laptop) |
| 2 | Phase 2 (training, many hours of GPU time) | Phase 4 checkpoints, Phase 5 (AWS cluster) |
| 3 | Phase 3 (evaluation, robustness, statistics) | Phase 5 finished; dry run of Phase 6 |
| 4 | Export real models; help with experiments | Rebuild worker with real models; Phase 6 (E3–E6) |
| 5 | Phase 7 (AI results, figures, report) | Phase 7 (DS results, figures, report) |

---

## Phase 0 — Setup (both, day 1, ~1 hour)

1. **GitHub.** One of you creates a **private** repository, uploads this
   folder, and invites the other. `.gitignore` already keeps secrets,
   datasets and models out of Git.
2. **Google Drive.** The AI lead copies the `ml/` and `system/` folders to
   `MyDrive/crop-disease-ds/` (the notebook expects exactly this path).
   Share the Drive folder with your partner.
3. **Accounts.**
   - Docker Hub (free), only needed for the multi-node cluster.
   - AWS Academy: open your course's Learner Lab (the DS course uses AWS Academy).
4. **DS lead's laptop:**
   - Install **Docker Desktop** (Windows: enable WSL 2 during install).
   - Install **Python 3.11+** and Git.
   - Windows users: run every `./script.sh` command in a **WSL (Ubuntu) terminal** or Git Bash, not PowerShell.
   - **Mac users:** the normal Terminal works for every command. In Docker Desktop →
     Settings → Resources, give Docker at least **4 CPUs and 8 GB memory** (the workers and
     databases need it). Apple Silicon (M1–M4) is fine: every image used here has an ARM version.

---

## Phase 1 — Data (AI lead, ~half a day)

### 1.1 Download the datasets

Create `ml/raw/` in Drive and unzip each dataset into the folder named in the
last column. On Mendeley pages use **"Download All"**.

| Crop | Role | Dataset | Put it in `ml/raw/...` |
|---|---|---|---|
| Rice | Training | RiceyLeafDisease — https://data.mendeley.com/datasets/t46kkgh2yw/1 | `rice_train` |
| Rice | Cross-source field test | RiceLeafBD — https://data.mendeley.com/datasets/kx9rx8p2mz | `rice_cross_riceleafbd` |
| Chili | Training | Chilli Leaf Disease Image Dataset — https://data.mendeley.com/datasets/tm3v4zmh7c | `chili_train` |
| Chili | Cross-source field test | Chili Leaf Disease Dataset (Bangladesh smartphone) — https://data.mendeley.com/datasets/wzc6r6w5w5 | `chili_cross_bangladesh` |
| Chili | Indonesian binary test | Yellow Disease dataset, West Java — https://data.mendeley.com/datasets/9x9kf9vwph | `chili_binary_westjava` |
| Tomato | Training | PlantVillage (search Kaggle for "PlantVillage dataset", use the **color** folder, tomato classes only) | `tomato_train` |
| Tomato | Cross-source "in-the-wild" test | PlantDoc — https://github.com/pratikkayal/PlantDoc-Dataset (Code → Download ZIP; image folders). Tomato classes only; leave out spider mites (only 2 images) | `tomato_cross_plantdoc` |

**Three traps to avoid:**
- Several datasets ship **pre-augmented copies** (e.g. "Augmented Dataset"
  folders). Never use them: augmented copies of the same leaf in both train
  and test inflate accuracy (data leakage). Only map the *original* folders.
- **West Java** is probably a Roboflow/LabelImg export (`train/images`,
  `train/labels`, `data.yaml`) and contains **chili, eggplant and long bean**.
  Unzip it to `ml/raw/westjava_download`, then convert:
  ```
  python tools/yolo_to_folders.py raw/westjava_download raw/chili_binary_westjava
  ```
  Then check whether the chili images can be separated from the other plants
  (class names, file names or the dataset description). **If they cannot, do
  not use this set** and say so in your limitations: testing a chili model on
  eggplant leaves would be invalid.
- **PlantDoc** has `train/` and `test/` sub-folders. Map *both* (e.g.
  `"train/Tomato leaf": healthy` and `"test/Tomato leaf": healthy`). They are
  all test data for you.

### 1.2 Fill in `ml/config.yaml`

Open `colab_pipeline.ipynb` in Colab (Runtime → T4 GPU) and run sections 1–2.
The **inspect** command prints every folder with images, e.g.

```
  "Original Dataset/Bacterial Spot": 412 images
  "Augmented Dataset/Bacterial Spot": 2000 images     <- skip this one
```

Copy the folder paths you want into `config.yaml` and map each one to **our
class name**. The same disease must get the *same* name in the training set
and its cross-source set (e.g. `leaf_curl` in both), otherwise they cannot be
compared. Classes that exist in only one dataset (e.g. Tungro, Anthracnose)
are left out of the cross-source set.

`max_per_class: 1500` caps the training-source images per class. This keeps
18 training runs inside free Colab GPU time and balances the classes. Mention
the cap in your report.

### 1.3 Prepare

Run notebook section 3 (`python prepare_data.py prepare`). It resizes to
224×224, strips EXIF/GPS data, groups duplicates by perceptual hash so they
always land in the same split, splits 70/15/15 stratified by class, and drops
any test image that duplicates a training image. Check the table it prints:
every class should have images in train, val and test.

### 1.4 Placeholder models for your partner

Run notebook section 4. It trains a 2-epoch model per crop (~10–15 minutes)
and exports them to `system/worker/models/`. Tell your partner they are in
the shared Drive.

**Checkpoint 1**
- Why do duplicates have to stay in the same split? What would happen otherwise?
- Why do we evaluate cross-source sets only on *shared* classes?
- Why is the West Java set a *binary* test (healthy vs diseased)?
- Write down how many images per class you have. It goes in the report's dataset table.

---

## Phase 2 — Training, experiment E1 (AI lead, several hours of GPU time)

Run notebook section 5. It trains **3 crops × 2 models × 3 seeds = 18 runs**.
It skips runs that already exist, so if Colab disconnects, just run the cell
again.

What `train.py` keeps identical between the two models (this is your
**controlled-variable** list for the methodology section): same splits, input
size 224, augmentation layers, head (global average pooling → dropout 0.3 →
softmax), weighted cross-entropy, Adam, batch 32, at most 30 epochs, early
stopping on validation loss with patience 5 that **starts after epoch 5**.

Why "starts after epoch 5"? During testing we saw that a CNN trained from
scratch needs a few epochs before its validation loss starts to fall. Early
stopping at that point would restore its useless epoch-1 weights, an unfair
handicap that would bias H1. Mention this design decision in the report.

MobileNetV2 trains in two phases within the same 30-epoch budget: frozen base
with lr 1e-3 (max 15 epochs), then the top 30 layers unfrozen with lr 1e-4
(max 15).

**Write down the TensorFlow version printed in section 1.** The DS lead must
put the same version in `system/worker/requirements.txt`.

**Checkpoint 2**
- Why three seeds? What does the ± in the results mean?
- Why is BatchNorm kept in inference mode (`training=False`) while fine-tuning MobileNetV2?
- Why are augmentation and pixel scaling layers *inside* the model? (Hint: what would the worker otherwise need to know?)

---

## Phase 3 — Evaluation, robustness and statistics (AI lead, ~2–3 hours)

Run notebook sections 6–9.

| Script | Experiment | Output |
|---|---|---|
| `evaluate.py --all` | E2: test split, cross-source sets, Indonesian binary set, rejection threshold, CPU speed | `results/eval/*.json`, confusion matrices in `results/figures/` |
| `robustness.py --all` | E2b: blur, low light, overexposure, JPEG, noise at severities 1–5 | `results/robustness.csv`, `results/figures/robustness_<crop>.png` |
| `stats.py` | H1 (McNemar per crop and seed, Wilcoxon), H2 (gap CIs), tables | `results/stats_summary.md` |
| `export_for_worker.py` | Picks the better model type per crop, median seed | `system/worker/models/<crop>.keras + .json` |

How to read the key numbers:
- **Rejection threshold τ** is the 10th percentile of validation confidence, so about 10% of uncertain images get "unable to diagnose". This rule is fixed *before* looking at test data.
- **Generalisation gap** = macro-F1 on the test split (shared classes only) minus macro-F1 on the cross-source set. H2 part 1 holds for a crop if the 95% CI of the gap is above 0 for every seed.
- **McNemar** compares the two models on the *same* test images: it only looks at images where exactly one model is right.

**Checkpoint 3**
- Why McNemar instead of a t-test on accuracy?
- Why is the deployed model the *median* seed and not the best one?
- Which corruption hurts each crop most, and why might that be?

---

## Phase 4 — The system on one laptop (DS lead, start in week 1)

You need: Docker Desktop running, and models in `system/worker/models/`.

**No models yet? Make placeholders yourself, no datasets needed.** They have the
real MobileNetV2 architecture with random weights, so predictions are nonsense
but the CPU cost per image is the same as the real model. That means the
**E3–E6 experiments give valid numbers with placeholders.** Swap in the real
models later and rebuild the worker.

```bash
cd system
docker build -t local/crop-worker:1 worker          # if not built yet (5-15 min)
docker run --rm -v "$PWD/scripts:/s" -v "$PWD/worker/models:/out" \
    local/crop-worker:1 python /s/make_placeholder_models.py /out
```

```bash
cd system

# 1. Settings and secrets
cp .env.example .env                 # change the two passwords inside
./scripts/make_secrets.sh localhost  # prints your API KEY - keep it

# 2. Match the training TensorFlow version
#    edit worker/requirements.txt -> tensorflow==<version from Colab>

# 3. Turn this laptop into a one-node Swarm with all three roles
docker swarm init
docker node update --label-add front=true --label-add compute=true --label-add replica=true $(docker node ls -q)

# 4. Build and start
./scripts/build_and_push.sh          # builds local/crop-gateway:1 and local/crop-worker:1
./scripts/deploy.sh
docker service ls                    # wait until every REPLICAS column shows n/n
```

The worker image is large (TensorFlow), so the first build takes 5–10 minutes.

Open **https://localhost** and accept the certificate warning (it is
self-signed). Choose a crop, upload a leaf photo and press **Check leaf**. No key
is needed in the page: Nginx attaches the API key itself.

**Useful commands**
```bash
docker service logs -f crop_worker            # worker log: one JSON line per job
docker service logs crop_gateway
docker service ps crop_worker                 # which node runs each worker
docker exec -it $(docker ps -q -f name=crop_db-replica) psql -U crop -c "select pg_is_in_recovery();"   # t = replica
docker exec -it $(docker ps -q -f name=crop_db-primary) psql -U crop -c "select application_name, state from pg_stat_replication;"  # streaming
docker exec -it $(docker ps -q -f name=crop_rabbitmq) rabbitmqctl list_queues   # messages waiting
docker stack rm crop                          # stop everything (data volumes are kept)
```

**Try a failure yourself:** upload several photos, then run
`docker kill $(docker ps -q -f name=crop_worker | head -1)`. Swarm starts a
replacement, and every job still finishes.

**Checkpoint 4**
- Walk through what happens, step by step, between pressing Diagnose and seeing the result.
- Why does the worker acknowledge the message only *after* the database commit? What would go wrong the other way round?
- Why can a job be processed twice, and why does that never produce two different results? (Look at the `UPDATE ... WHERE status <> 'done'`.)
- Why does `/api/result` read from the replica first, and when does it fall back to the primary?
- Why does each worker use only 1 CPU thread (`WORKER_THREADS=1`)?

---

## Phase 5 — The real cluster: 3 nodes (DS lead, both help)

### 5.1 Create the machines (AWS Academy Learner Lab)

1. Start the lab, open the AWS console, then go to **EC2 → Launch instances**:
   - 3 instances, **Ubuntu 24.04**, type **t3.medium** (2 vCPU, 4 GB) if allowed, otherwise the largest your lab allows
   - 30 GB disk, key pair **vockey** (download the key from the lab page)
   - all three in the **same security group**
2. Security group inbound rules:

   | Port | Protocol | Source | Why |
   |---|---|---|---|
   | 22 | TCP | My IP | SSH |
   | 443, 80 | TCP | Anywhere | the web app |
   | 2377 | TCP | the security group itself | Swarm management |
   | 7946 | TCP + UDP | the security group itself | Swarm node communication |
   | 4789 | UDP | the security group itself | overlay network traffic |

3. Name them `node-a`, `node-b`, `node-c`. On each one:
   ```bash
   sudo hostnamectl set-hostname node-a      # node-b / node-c on the others
   git clone <your private repo URL> crop && cd crop/system
   bash scripts/setup_node.sh                 # installs Docker + chrony (NTP time sync)
   exit                                       # log in again so docker works without sudo
   ```

> **Learner Lab notes:** sessions end after a few hours and the instances
> stop. When you restart the lab they keep their **private** IPs (Swarm keeps
> working) but get **new public IPs**. Then regenerate the certificate
> (`./scripts/make_secrets.sh <new IP>` after deleting `secrets/tls.*`) and
> redeploy. Stop the instances when you finish, to save credits.
>
> **No AWS?** Use two laptops on the same network (a phone hotspot works
> better than campus Wi-Fi, which often blocks these ports). Laptop 1 gets
> `front=true`, laptop 2 gets `compute=true` and `replica=true`.

### 5.2 Form the Swarm

```bash
# Node A (manager): use its PRIVATE IP (ip -4 addr show ens5)
docker swarm init --advertise-addr <NODE_A_PRIVATE_IP>
# it prints a "docker swarm join --token ..." command: run it on node-b and node-c

# back on Node A: labels decide which node runs what
docker node update --label-add front=true   node-a
docker node update --label-add replica=true node-b
docker node update --label-add compute=true node-b
docker node update --label-add compute=true node-c
docker node ls
```

### 5.3 Images, secrets, deploy (Node A)

Nodes B and C cannot see images built on Node A, so push them to Docker Hub.
Copy the **real** models into `system/worker/models/` on Node A first, using
`scp` or by committing them to a private branch.

```bash
cd ~/crop/system
cp .env.example .env && nano .env          # REGISTRY=<your Docker Hub username>, new passwords
./scripts/make_secrets.sh <NODE_A_PUBLIC_IP>
docker login
./scripts/build_and_push.sh push
./scripts/deploy.sh
docker service ls
docker service ps crop_worker              # 2 workers on node-b, 2 on node-c
```

Open `https://<NODE_A_PUBLIC_IP>` and test it like in Phase 4.

**Checkpoint 5**
- Which node is a single point of failure, and what would remove it? (Put this in Limitations.)
- How do nodes find services such as `rabbitmq` or `db-primary`? (Naming: Swarm's DNS on the overlay network.)
- Why must node clocks be synchronised, and why does the analysis avoid depending on it? (Both job timestamps come from the primary's clock; replication lag is measured with one clock.)

---

## Phase 6 — Experiments E3–E6 (both, ~1 day)

**Preparation:**
- AI lead: run `python experiments/pick_test_images.py` where the data lives
  (Colab or laptop) and commit `experiments/test_images/` (about 210 small
  images). Every load test uses this fixed pool.
- On your laptop: `cd experiments && pip install -r requirements.txt` and
  `export API_KEY=<the key>`.
- On Node A: `cd ~/crop/experiments && git pull`. The first `./toolbox.sh`
  call builds a small analysis image.

**Run-ID names matter.** `summarize_ds.py` recognises them by name. Use
exactly the IDs below. Keep a lab notebook: date, time, run ID, anything
unusual.

### E3 — Load test (laptop, ~1 hour)

```bash
./run_e3.sh https://<NODE_A_PUBLIC_IP>        # 10/25/50/100 users x 3 repetitions x 5 min
```
Then on Node A, for each of the 12 run IDs (`e3_u10_r1` … `e3_u100_r3`):
```bash
./toolbox.sh analyze.py --run-id e3_u50_r1 --skip 60     # first minute = warm-up, excluded
```
Report **server-side latency** from `analyze.py` (exact, measured on the primary's clock).
Locust's "E2E" time also includes the 0.5 s polling interval of the client,
so it is always a little higher. Explain this difference in the report.

### E4 — Scaling (Node A, ~1 hour, fully automatic)

```bash
JOBS=300 ./run_e4.sh
```
This runs 1, 2 and 4 workers with a 300-job burst each, after a 90 s warm-up.

### E5 — Fault tolerance (laptop + Node B/C, ~40 min)

**E5a, worker crash** (3 repetitions, r1–r3). Two terminals:
```bash
# Laptop: 5-minute load
RUN_ID=e5_worker_r1 locust -f locustfile.py --headless -u 50 -r 10 -t 5m --host https://<NODE_A_PUBLIC_IP> --only-summary
# Node B, about 2 minutes after the start:
./kill_worker.sh                    # prints e.g. "10:42:07 UTC - killing worker container ..."
```
Then on Node A:
```bash
./toolbox.sh analyze.py --run-id e5_worker_r1 --skip 30 --fail-utc 10:42:07
```

**E5b, node crash** (3 repetitions): the same, but on **Node C** run
`sudo ./partition_node.sh on` at about 2 minutes (note the printed time),
and `sudo ./partition_node.sh off` after the run. Run IDs: `e5_node_r1` … `r3`.
Cutting the network is a harsher test than a clean shutdown: nobody is told,
so RabbitMQ (heartbeats every 10 s) and Swarm have to *detect* the failure.

The analysis gives lost jobs, jobs processed twice, the throughput dip, the
recovery time, and a timeline plot (`results/<run_id>_timeline.png`) that is
ready for the report.

### E6 — Replication (Node A + laptop, ~45 min)

```bash
# lag without load (3 x 5 min)
./toolbox.sh replication.py lag --run-id e6_idle_r1 --duration 300
# lag under load: start Locust with 50 users on the laptop first (RUN_ID=e6_load_bg), then:
./toolbox.sh replication.py lag --run-id e6_load_r1 --duration 300

# read availability while the primary is down
./toolbox.sh replication.py availability --before
docker service scale crop_db-primary=0
./toolbox.sh replication.py availability     # expected: reads OK from replica, upload 503
docker service scale crop_db-primary=1
```

### Summary

```bash
./toolbox.sh summarize_ds.py      # -> results/ds_summary.md with the H3, H4, H5 decisions
```

**Checkpoint 6**
- E4: why does efficiency drop below 1? (Shared node resources, gateway and queue overhead, network.) Where is the bottleneck?
- E3: does Little's Law (predicted L vs measured L) hold? What does it tell you about the measurements?
- E5: why can recovery after a *node* failure take longer than after a *worker* crash?
- E6: why is the replica's lag bigger under load?

---

## Phase 7 — Results and report (both)

| Result | File |
|---|---|
| H1, H2, robustness and binary tables | `ml/results/stats_summary.md` |
| Confusion matrices, robustness plots | `ml/results/figures/` |
| H3, H4, H5 tables and decisions | `experiments/results/ds_summary.md` |
| Failure timelines (E5) | `experiments/results/e5_*_timeline.png` |
| Raw numbers per run | `experiments/results/runs.csv`, `ml/results/eval/*.json` |

Write the report yourselves, in your own words. Report results honestly,
including hypotheses that are **not** supported. A rejected hypothesis with a
good explanation is a perfectly valid research result. Update the AI-use
declaration with how you used AI during implementation.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Folder "..." not found` in prepare | Folder names must match `inspect` output exactly, including spaces and capitals |
| Colab disconnects during training | Run the training cell again; finished models are skipped |
| Worker keeps restarting | `docker service logs crop_worker`. Usually a TensorFlow version mismatch with Colab (fix `worker/requirements.txt`, rebuild) or empty `worker/models/` |
| `REPLICAS 0/1` for nginx/gateway | Node labels missing (`docker node inspect node-a --format '{{.Spec.Labels}}'`) |
| Node B/C can't pull images | `REGISTRY` in `.env` must be your Docker Hub user; run `build_and_push.sh push` and deploy with `deploy.sh` (it passes registry auth) |
| Nodes can't join the Swarm / overlay doesn't work | Security group ports 2377, 7946 (TCP+UDP), 4789 (UDP) |
| Browser upload says 401 | Nginx did not attach the API key: check `docker service logs crop_nginx`, then `docker stack rm crop` and `./scripts/deploy.sh` |
| Replica never starts | `docker service logs crop_db-replica`. If you changed `repl_password.txt` after the first deploy, remove the old volumes: `docker stack rm crop`, then `docker volume rm crop_pg_primary crop_pg_replica` on the right nodes |
| `the input device is not a TTY` | Already handled in `toolbox.sh`; update to the latest version from the repo |
| Lost a job in E5? | Check `docker service logs crop_worker` for `"event": "failed"`. A job fails after 3 attempts (e.g. a corrupt image), which is not the same as a lost job |
