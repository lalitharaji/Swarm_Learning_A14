# Swarm Learning on MNIST — Basic Prototype

A decentralized collaborative machine learning system where multiple independent
peers train on local MNIST partitions and exchange **model parameters** (never raw
data) to learn a global model — without any permanently central aggregation server.

## Current Stage

✅ **Stage 1** — Docker setup and six peer initialization (delivered)

✅ **Stage 2** — MNIST dataset downloading and partitioning (delivered)

✅ **Stage 3** — Basic CNN implementation and local training (delivered)

✅ **Stage 4** — Peer-to-peer communication (delivered)

✅ **Stage 5** — Decentralized model aggregation (delivered)

✅ **Stage 6** — Repeated collaborative training and global model evaluation (delivered)

- [ ] Final report — experiment results and IID vs Non-IID comparison

---

## Stage 1 — Docker Setup and Six Peer Initialization (Delivered)

### Technology Stack

- Python 3.10
- PyTorch 2.2 (CPU)
- MNIST via torchvision
- CNN: Conv2D → ReLU → MaxPool → Conv2D → ReLU → MaxPool → Flatten → FC → Output(10)
- FastAPI + Uvicorn (peer HTTP API)
- Docker + Docker Compose

### Architecture

Six independent Docker containers (`swarm-peer-1` … `swarm-peer-6`) on a shared
bridge network (`swarmnet`). Each peer owns a unique `PEER_ID`, an identical CNN
model instance, and (from Stage 2) its own MNIST data partition.

### Delivered Components

- `Dockerfile`, `docker-compose.yml`, `requirements.txt` — six peer services.
- `peer/main.py` — FastAPI app with `GET /health`, `GET /model`, `POST /model`.
- `peer/swarm.py` — `Peer` class (init, `get_state_dict`, `load_state_dict`).
- `models/cnn.py` — `BasicCNN` + `train_model` (CrossEntropyLoss + Adam) + `evaluate_model`.

---

## Stage 2 — MNIST Dataset Downloading and Partitioning (Delivered)

- `data/mnist.py`:
  - `get_mnist_dataset(root, train)` — downloads MNIST via torchvision.
  - `get_test_dataset(root)` — common test set (10,000 images).
  - `partition_dataset(dataset, num_partitions, strategy)` — IID (contiguous equal split) or Non-IID (label-based round-robin ownership).
  - `get_peer_dataset(peer_id, ...)` — per-peer training subset.
  - `make_dataloader(dataset, batch_size, shuffle)` — batching helper.

---

## Stage 3 — Basic CNN Implementation and Local Training (Delivered)

- `models/cnn.py`:
  - `BasicCNN`: Conv2D → ReLU → MaxPool → Conv2D → ReLU → MaxPool → Flatten → FC → Output(10).
  - `train_model(...)`: local training with **CrossEntropyLoss** + **Adam**, configurable epochs and batch size.
  - `evaluate_model(...)`: accuracy helper.

---

## Stage 4 — Peer-to-Peer Communication (Delivered)

- `communication/p2p_client.py`:
  - `peer_base_url(peer_id)` → `http://peer{peer_id}:8000`.
  - `send_model(peer, target_peer_id, timeout)` → serialize + push via `POST /model`.
  - `send_state_dict(target_peer_id, state_dict, timeout)` → push state dict directly.
  - `fetch_model(peer_id, timeout)` → `GET /model`.
- FastAPI endpoints on each peer: `GET /model`, `POST /model`.

---

## Stage 5 — Decentralized Model Aggregation (Delivered)

- `aggregation/swarm.py`:
  - `average_state_dicts(state_dicts)` — swarm-style element-wise mean of model state dicts.
  - `run_aggregation_round(coordinator, participants, ...)` — coordinator collects participant models via P2P fetch, averages, distributes aggregated model back to all participants.

---

## Stage 6 — Repeated Collaborative Training and Global Model Evaluation (Delivered)

- `aggregation/swarm.py`:
  - `run_swarm_round(coordinator, participants, local_train_fn, ...)` — full round: local training → P2P exchange → decentralized aggregation.
  - `run_collaborative_rounds(peers, num_rounds, local_train_fn)` — repeats rounds with a rotating coordinator.
  - `evaluate_global_model(aggregated_state_dict, test_loader, device)` — evaluates the final aggregated global model on the common MNIST test set.

---

## Swarm Learning Workflow Status

| Step | Stage | Status |
|---|---|---|
| 1. Initialize peers | Stage 1 | ✅ Done |
| 2. Distribute data partitions | Stage 2 | ✅ Done |
| 3. Init same CNN + local training | Stage 3 | ✅ Done |
| 4. P2P parameter exchange | Stage 4 | ✅ Done |
| 5. Decentralized aggregation | Stage 5 | ✅ Done |
| 6. Repeat rounds + global eval | **Stage 6** | ✅ Done |

---

## Build, Run, and Operations Commands

```bash
# 1. Build all six peer images
docker compose build

# 2. Start all peers
docker compose up -d

# 3. Watch logs
docker compose logs -f

# 4. Check peer health
docker compose ps

# 5. Query a specific peer health endpoint
curl http://localhost:8001/health   # Peer 1
curl http://localhost:8002/health   # Peer 2
...

# 6. Check peer-to-peer communication (GET model from Peer 2 via Peer 1)
docker compose exec swarm-peer-1 python -c "import requests; r = requests.get('http://peer2:8000/model', timeout=10); print(r.status_code, r.json()['peer_id'])"

# 7. Stop all peers
docker compose down
```

Expected peer log output per container:

```
INFO - Peer 1 initialized with CNN on device cpu
INFO - Peer 1 initialized successfully
```

---

## Next Step

Proceed to the final report: record experiment results (local loss/accuracy,
global test accuracy, communication rounds, training time, convergence) and
compare IID vs Non-IID training.
