# From Lab to Field: Distributed Crop Disease Detection

Leaf-disease diagnosis for rice, chili and tomato (MobileNetV2 vs. a CNN trained
from scratch), deployed as a fault-tolerant distributed system on Docker Swarm.
Final project for Distributed Systems & Artificial Intelligence, BINUS University International.

**Start here: [GUIDE.md](GUIDE.md)**, a step-by-step build guide with checkpoints.

| Folder | Contents |
|---|---|
| `ml/` | Data preparation, training (E1), evaluation (E2), robustness, statistics (H1, H2), Colab notebook |
| `system/` | FastAPI gateway, RabbitMQ worker, PostgreSQL primary + streaming replica, MinIO, Nginx (TLS), web page, Swarm stack |
| `experiments/` | Load test (E3), scaling (E4), failure injection (E5), replication lag and availability (E6), analysis (H3–H5) |

Hypotheses (from the proposal):
- **H1** MobileNetV2 > scratch CNN in macro-F1, with lower training time
- **H2** Macro-F1 drops on cross-source field images; the drop is smaller for MobileNetV2
- **H3** Parallel efficiency ≥ 0.7 at 4 workers on 2 nodes
- **H4** No job lost under worker or node failure; recovery ≤ 60 s
- **H5** 95th-percentile replication lag ≤ 1 s
