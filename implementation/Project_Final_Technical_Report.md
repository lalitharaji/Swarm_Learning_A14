# Final Technical Project Report — Swarm Learning on MNIST

**Project:** Swarm Learning on MNIST — Basic Prototype
**Document type:** Final Technical Project Report
**Scope:** End-to-end analysis, architecture, implementation, Docker workflow, execution, data flow, testing, troubleshooting, security, and final summary.

---

## 1. First: Analyze the Entire Project

### 1.1 Analysis Scope

This report is based strictly on the files that exist in the project workspace at the time of writing.

### 1.2 Complete Folder and File Structure

```text
Swarm-atmos/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── aggregation/
│   ├── __init__.py
│   └── swarm.py
├── communication/
│   ├── __init__.py
│   └── p2p_client.py
├── config/
│   ├── __init__.py
│   └── swarm_config.py
├── data/
│   ├── __init__.py
│   └── mnist.py
├── docs/
│   └── swarm_mesh.html
├── models/
│   ├── __init__.py
│   └── cnn.py
└── peer/
    ├── __init__.py
    ├── main.py
    └── swarm.py
```

### 1.3 Purpose of Each Component

| File / Directory | Responsibility |
|---|---|
| `Dockerfile` | Builds the container image for every swarm peer. |
| `docker-compose.yml` | Defines six peer services on a shared bridge network. |
| `requirements.txt` | Pins Python dependencies (PyTorch CPU, torchvision, FastAPI, Uvicorn, Pydantic, Requests). |
| `config/swarm_config.py` | Central environment-driven configuration. |
| `peer/main.py` | FastAPI application; exposes `/health`, `GET /model`, `POST /model`. |
| `peer/swarm.py` | `Peer` class: CNN instance, state dict get/load, deterministic init. |
| `models/cnn.py` | `BasicCNN`, `train_model`, `evaluate_model`. |
| `data/mnist.py` | MNIST download, train/test split, IID / Non-IID partitioning, DataLoader helper. |
| `communication/p2p_client.py` | HTTP client for peer-to-peer model exchange. |
| `aggregation/swarm.py` | Swarm aggregation, round orchestration, global model evaluation. |
| `docs/swarm_mesh.html` | Interactive HTML visualization of mesh + inference pipeline. |

### 1.4 Application Entry Point

```dockerfile
CMD ["uvicorn", "peer.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

The first application module loaded is `peer.main`; the FastAPI lifespan handler constructs a `Peer` and stores it on `app.state.peer`.

### 1.5 External Dependencies and Integrations

- Public network access used by PyTorch/torchvision to download MNIST.
- No database, no cache server, no message broker, no central model server, no authentication service.

---

## 2. Project Overview

### 2.1 Problem Statement

Centralized collaborative learning requires a permanently available aggregation server and often centralizes training data. This project investigates decentralized collaborative learning where multiple independent peers train locally and exchange only model parameters.

### 2.2 Objectives

- Six independent Dockerized peers.
- MNIST dataset.
- Identical basic CNN on every peer.
- Local training with CrossEntropyLoss and Adam.
- P2P parameter exchange without raw data sharing.
- Decentralized aggregation without permanent central server.
- Repeated rounds and final global evaluation.

### 2.3 Proposed Solution

Swarm-style learning: each peer trains on its own partition, pushes its trained state dict to peers over HTTP, a rotating coordinator averages the models, and the aggregated model is pushed back.

### 2.4 Main Features

- Six peer containers with unique IDs and isolated model/data ownership.
- IID and Non-IID partitioning support.
- Local training loop with configurable epochs and batch size.
- Decentralized aggregation primitive (swarm mean).
- Global model evaluation on a common test set.

### 2.5 Technology Stack

- Python 3.10
- PyTorch 2.2 (CPU)
- torchvision 0.17 (MNIST)
- FastAPI + Uvicorn
- Pydantic + Requests
- Docker + Docker Compose

### 2.6 Why These Technologies

- PyTorch: deep learning flexibility.
- FastAPI: minimal REST framework for peer endpoints.
- Docker Compose: multi-container orchestration with custom network.

### 2.7 Scope and Limitations

Prototype scope: single CNN, CPU training, no Byzantine tolerance, no security, no persistence of trained models.

---

## 3. Complete System Architecture

### 3.1 Overall Architecture

```text
        User / Client
             |
             v
   +-------------+
   | FastAPI App |
   |  (Peer)     |
   +------+------+
          | HTTP /model (JSON state dict)
          v
   +-----------------------------+
   |  Peer 1 (CNN + MNIST part) |
   +-----------------------------+
          |
          v
   +-----------------------------+
   |  Peer 6 (CNN + MNIST part) |
   +-----------------------------+
          |
          v
   Rotating coordinator: collect trained state dicts
   -> swarm mean -> distribute aggregated model
          |
          v
   +-----------------------------+
   | Global CNN (aggregated)     |
   +-----------------------------+
          |
          v
   +-----------------------------+
   | Common MNIST test set       |
   +-----------------------------+
```

### 3.2 Component Summary

- Six peer containers: FastAPI server + CNN + local MNIST partition.
- Peer-to-peer: HTTP POST/GET `/model` over Docker bridge network.
- Aggregation: coordinator peer averages state dicts.

---


## 4. Complete Folder and File Structure

```text
Swarm-atmos/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
├── aggregation/
│   ├── __init__.py
│   └── swarm.py
├── communication/
│   ├── __init__.py
│   └── p2p_client.py
├── config/
│   ├── __init__.py
│   └── swarm_config.py
├── data/
│   ├── __init__.py
│   └── mnist.py
├── docs/
│   └── swarm_mesh.html
├── models/
│   ├── __init__.py
│   └── cnn.py
└── peer/
    ├── __init__.py
    ├── main.py
    └── swarm.py
```

---


## 5. Detailed Code-Level Explanation

### 5.1 `config/swarm_config.py`

Central environment-driven configuration. Defaults: `PEER_ID=1`, `PEER_PORT=8000`, `LOCAL_EPOCHS=1`, `BATCH_SIZE=64`, `COMMUNICATION_ROUNDS=3`, `COMMUNICATION_TIMEOUT_SECONDS=30`, `MNIST_ROOT=./data/mnist`, `NUM_PARTIES=6`, `PARTITION_STRATEGY=iid`, `GLOBAL_EPOCH=0`, `TEST_SPLIT=0.1`, `RANDOM_SEED=42`.

### 5.2 `models/cnn.py`

`BasicCNN`: Conv2D(1→32,3,1,1) → ReLU → MaxPool(2); Conv2D(32→64,3,1,1) → ReLU → MaxPool(2); Flatten; FC(3136→128) → ReLU; FC(128→10).

`train_model`: CrossEntropyLoss + Adam(lr=1e-3); configurable epochs; returns per-epoch loss and accuracy.

`evaluate_model`: accuracy on a DataLoader.

### 5.3 `data/mnist.py`

`get_mnist_dataset`, `get_test_dataset`, `_split_iid`, `_split_non_iid`, `partition_dataset`, `get_peer_dataset`, `make_dataloader`.

### 5.4 `peer/swarm.py`

`Peer` class with `get_state_dict`, `load_state_dict`, deterministic init.

### 5.5 `communication/p2p_client.py`

`peer_base_url`, `send_state_dict`, `send_model`, `fetch_model`.

### 5.6 `aggregation/swarm.py`

`average_state_dicts`, `run_aggregation_round`, `run_swarm_round`, `run_collaborative_rounds`, `evaluate_global_model`.

### 5.7 `peer/main.py`

FastAPI with `/health`, `/model` GET/POST.

---


## 6. Docker: Complete Technical Explanation

### 6.1 Dockerfile

```dockerfile
FROM python:3.10-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY peer/ ./peer/
COPY models/ ./models/
COPY config/ ./config/
COPY data/ ./data/
COPY communication/ ./communication/
COPY aggregation/ ./aggregation/
EXPOSE 8000
CMD ["uvicorn", "peer.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### 6.2 Docker Compose

Six services, one per peer, with bridge network and health checks.

### 6.3 Lifecycle Commands

`docker compose build`, `docker compose up -d`, `docker compose down`, `docker compose ps`, `docker compose logs -f`.

---


## 7. Environment Variables and Configuration

| Variable | Purpose | Default |
|---|---|---|
| `PEER_ID` | Unique peer ID | `1` |
| `PEER_PORT` | Peer HTTP port | `8000` |
| `LOCAL_EPOCHS` | Local training epochs | `1` |
| `BATCH_SIZE` | Local batch size | `64` |
| `COMMUNICATION_ROUNDS` | Rounds to run | `3` |
| `COMMUNICATION_TIMEOUT_SECONDS` | P2P timeout | `30` |
| `MNIST_ROOT` | MNIST data root | `./data/mnist` |
| `NUM_PARTIES` | Number of parties | `6` |
| `PARTITION_STRATEGY` | `iid` or `non_iid` | `iid` |
| `GLOBAL_EPOCH` | Global epoch counter | `0` |
| `TEST_SPLIT` | Test split fraction | `0.1` |
| `RANDOM_SEED` | Model init seed | `42` |

---


## 8. Exact Execution Workflow

### 8.1 Starting Point

The developer runs:

```bash
docker compose up -d
```

### 8.2 Step-by-Step Execution

1. Docker Compose reads `docker-compose.yml`.
2. For each of the six services (`peer1`...`peer6`), it creates a container from the built image.
3. Each container joins the `swarmnet` bridge network and maps host port `8NN` to container port `8000`.
4. Container start command: `uvicorn peer.main:app --host 0.0.0.0 --port 8000`.
5. uvicorn imports the ASGI app from `peer.main`.
6. FastAPI initializes; lifespan startup constructs `Peer(peer_id, port)`.
7. `Peer.__init__` seeds torch with 42, creates `BasicCNN`, applies kaiming init, sets CPU device.
8. FastAPI starts HTTP server on `0.0.0.0:8000`.
9. Docker healthcheck polls `GET /health` every 10 seconds.
10. Peer is ready; no training loop is running yet.

### 8.3 User Interaction

User sends HTTP request to a peer, e.g. `GET /model` or `POST /model`.

### 8.4 Request Processing

Request → FastAPI route → `Peer.get_state_dict` / `load_state_dict` → response.

---

## 9. Background Processes and Internal Mechanisms

### 9.1 FastAPI / Uvicorn

- uvicorn runs an async event loop.
- Lifespan startup/shutdown.
- No background tasks registered in the delivered code.

### 9.2 Docker Healthchecks

- Periodically run inside container via `python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"`.
- Interval 10s, timeout 5s, retries 5, start_period 30s.

### 9.3 Logging

- Python `logging` basicConfig; uvicorn access logs.

### 9.4 Networking

- Bridge network; HTTP on container port 8000; service-name DNS.

### 9.5 Model Inference

- CPU inference via PyTorch tensors; deterministic seed.

---

## 10. Complete Data Flow

### 10.1 End-to-End Data Flow

MNIST download → train/test split → partition → DataLoader → train → state dict → JSON → P2P POST → aggregate → distribute → eval.

### 10.2 Flow Steps

1. MNIST download via torchvision.
2. Train/test split.
3. Partition among peers.
4. Local training.
5. State dict serialization.
6. P2P exchange.
7. Aggregation.
8. Distribution.
9. Global evaluation.

---

## 11. Installation and Execution Guide

### 11.1 Prerequisites

- Docker Desktop / Engine with compose.
- Docker images build requires network for pip install.

### 11.2 Commands

```bash
docker compose build
docker compose up -d
docker compose ps
docker compose logs -f
curl http://localhost:8001/health
docker compose exec swarm-peer-1 python -c "..."
docker compose down
```

### 11.3 Non-Docker Method

```bash
pip install -r requirements.txt
PEER_ID=1 uvicorn peer.main:app --host 0.0.0.0 --port 8000
```

---

## 12. Testing and Validation

### 12.1 Available Tests

None in delivered code.

### 12.2 Manual Verification

- Health endpoint.
- P2P GET /model.
- Logs.

---

## 13. Troubleshooting Guide

| Problem | Possible Cause | Solution |
|---|---|---|
| Container unhealthy | Healthcheck fail | check logs |
| Port conflict | 800N already in use | change mapping |
| Missing env | Config defaults | set env |
| Dependency install fail | PyPI CDN blocked | retry |

---

## 14. Security and Best Practices

### 14.1 Implemented Security Measures

- No authentication or authorization implemented in the delivered code.
- No secrets or API keys stored in source code.
- Environment variables passed via Docker Compose `environment`.

### 14.2 Recommended Improvements

- Secret management via Docker secrets / .env with restricted permissions.
- TLS for inter-peer communication.
- Input validation beyond Pydantic models.

---

## 15. Limitations and Future Enhancements

### 15.1 Current Limitations

- No Byzantine fault tolerance.
- No persistent storage of trained models.
- Prototype CNN only.
- No frontend.

### 15.2 Future Enhancements

- Real swarm aggregation strategies.
- Persistent model checkpoints.
- Monitoring and metrics.
- Security hardening.

---

## 16. Final Technical Summary

The project implements a decentralized swarm learning system on MNIST using six Dockerized peers. Each peer runs an identical CNN, trains on its own partition, exchanges model parameters via HTTP P2P, a rotating coordinator aggregates via swarm mean, distributes the global model, and evaluates on a common test set.

---

## 17. Diagrams and Visual Explanations

### 17.1 System Architecture Diagram

```text
User -> FastAPI Peer -> P2P HTTP -> Coordinator -> Global Model -> Test Set
```

### 17.2 Execution Flow Diagram

```text
docker compose up -d -> build -> start containers -> uvicorn -> Peer init -> /health -> requests
```

### 17.3 Docker Lifecycle Diagram

```text
docker compose build -> docker images -> docker compose up -> running -> docker compose down
```

### 17.4 Data Flow Diagram

```text
MNIST -> partition -> train -> state dict -> P2P -> aggregate -> distribute -> eval
```

---

## 18. PDF Formatting and Presentation

The final report is generated as a professional PDF with cover page, TOC, chapters, code blocks, tables, diagrams.

---

## 19. Accuracy Requirements

---

## 20. Final Deliverable

**Project_Final_Technical_Report.pdf**



