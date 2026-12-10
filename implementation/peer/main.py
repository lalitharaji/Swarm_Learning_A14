import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from aggregation.swarm import run_aggregation_round
from config.swarm_config import PEER_ID, PEER_PORT, LOCAL_EPOCHS, BATCH_SIZE, NUM_PARTIES, PARTITION_STRATEGY
from peer.swarm import Peer
from models.cnn import train_model
from data.mnist import get_peer_dataset, make_dataloader

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

logger = logging.getLogger("peer.main")


class ModelExchangeRequest(BaseModel):
    """Payload used to exchange model parameters between peers."""

    state_dict: Dict[str, Any]


class AggregateRequest(BaseModel):
    """Payload used to instruct an elected leader peer to aggregate a round."""

    participants: Optional[List[int]] = None


# Training lock to prevent conflicting training operations on the same peer
_training_lock = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    peer: Peer = Peer(peer_id=PEER_ID, port=PEER_PORT)
    app.state.peer = peer
    app.state.training_in_progress = False
    logger.info("Peer %d initialized successfully", PEER_ID)
    yield
    logger.info("Peer %d shut down", PEER_ID)


app = FastAPI(
    title=f"Swarm Learning Peer {PEER_ID}",
    description="Decentralized peer node for Swarm Learning on MNIST.",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    """Lightweight liveness probe for Docker healthchecks and peers."""
    return {
        "peer_id": PEER_ID,
        "status": "ready",
        "message": f"Swarm peer {PEER_ID} is up and running",
    }


@app.get("/model")
def get_model() -> Dict[str, Any]:
    """Return the peer's current model state dict (JSON-serializable)."""
    peer = app.state.peer
    return {
        "peer_id": PEER_ID,
        "state_dict": {k: v.tolist() for k, v in peer.get_state_dict().items()},
    }


@app.post("/train")
def local_train(
    strategy: Optional[str] = Query(default=None, description="Partition strategy: 'iid' or 'non_iid'"),
) -> Dict[str, Any]:
    """Trigger local training on this peer's CNN using its own dataset.

    Trains the existing model (weights carry over from previous rounds)
    for the configured number of local epochs on the peer's partitioned
    MNIST data. Returns a clear training status.

    Raises:
        429: If training is already in progress on this peer.
        500: If local training fails.
    """
    global _training_lock

    # Prevent conflicting training operations on the same peer
    if _training_lock:
        raise HTTPException(status_code=429, detail="Training already in progress on this peer")

    _training_lock = True

    try:
        peer = app.state.peer
        active_strategy = strategy or PARTITION_STRATEGY

        # Get peer's partitioned MNIST dataset
        dataset = get_peer_dataset(peer_id=peer.peer_id, strategy=active_strategy)

        # Create DataLoader from the peer's local partition
        train_loader = make_dataloader(dataset, batch_size=BATCH_SIZE)

        # Train the existing model -- weights carry over to next round
        history = train_model(
            model=peer.model,
            train_loader=train_loader,
            epochs=LOCAL_EPOCHS,
            device=peer.device,
        )

        return {
            "status": "ok",
            "peer_id": PEER_ID,
            "strategy": active_strategy,
            "message": "Local training completed",
            "local_epochs": LOCAL_EPOCHS,
            "history": history,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error("Local training failed on peer %d: %s", PEER_ID, e)
        raise HTTPException(status_code=500, detail=f"Local training failed: {e}")
    finally:
        _training_lock = False


@app.post("/model")
def receive_model(exchange: ModelExchangeRequest) -> Dict[str, Any]:
    """Receive and locally load a model state dict pushed by another peer."""
    peer = app.state.peer
    peer.load_state_dict(exchange.state_dict)
    return {"status": "ok", "peer_id": PEER_ID, "loaded": True}


@app.post("/aggregate")
def leader_aggregate(req: Optional[AggregateRequest] = None) -> Dict[str, Any]:
    """Act as round leader: fetch peer models over swarmnet, average, and distribute."""
    peer = app.state.peer
    participants = (req.participants if req and req.participants else list(range(1, NUM_PARTIES + 1)))
    try:
        aggregated = run_aggregation_round(coordinator=peer, participants=participants)
        return {
            "status": "ok",
            "leader_peer_id": PEER_ID,
            "participants": participants,
            "num_parameters": len(aggregated),
        }
    except Exception as e:
        logger.error("Leader aggregation failed on peer %d: %s", PEER_ID, e)
        raise HTTPException(status_code=500, detail=f"Leader aggregation failed: {e}")
