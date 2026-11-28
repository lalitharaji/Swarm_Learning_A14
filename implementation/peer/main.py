import logging
from contextlib import asynccontextmanager
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel

from config.swarm_config import PEER_ID, PEER_PORT
from peer.swarm import Peer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger("peer.main")


class ModelExchangeRequest(BaseModel):
    """Payload used to exchange model parameters between peers."""

    state_dict: Dict[str, Any]


@asynccontextmanager
async def lifespan(app: FastAPI):
    peer: Peer = Peer(peer_id=PEER_ID, port=PEER_PORT)
    app.state.peer = peer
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


@app.post("/model")
def receive_model(exchange: ModelExchangeRequest) -> Dict[str, Any]:
    """Receive and locally load a model state dict pushed by another peer."""
    peer = app.state.peer
    peer.load_state_dict(exchange.state_dict)
    return {"status": "ok", "peer_id": PEER_ID, "loaded": True}
