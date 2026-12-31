
import math
import os
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from torch.utils.data import Dataset

from aggregation.swarm import run_aggregation_round
from config.swarm_config import (
    PEER_ID,
    PEER_PORT,
    LOCAL_EPOCHS,
    BATCH_SIZE,
    NUM_PARTIES,
    PARTITION_STRATEGY,
)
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
    """Payload used to instruct an elected leader peer to aggregate."""

    participants: Optional[List[int]] = None


# --------------------------------------------------
# LABEL FLIPPING ATTACK
# --------------------------------------------------

class LabelFlippingDataset(Dataset):
    """
    Label-flipping attack:
    0 -> 1, 1 -> 2, ..., 9 -> 0

    Original images remain unchanged.
    Only the labels returned during training are modified.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]

        poisoned_label = (int(label) + 1) % 10

        return image, poisoned_label


# Training lock to prevent conflicting operations
_training_lock = False


# --------------------------------------------------
# PEER INITIALIZATION
# --------------------------------------------------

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


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "peer_id": PEER_ID,
        "status": "ready",
        "message": f"Swarm peer {PEER_ID} is up and running",
    }


# --------------------------------------------------
# GET MODEL
# --------------------------------------------------

@app.get("/model")
def get_model() -> Dict[str, Any]:
    peer = app.state.peer

    return {
        "peer_id": PEER_ID,
        "state_dict": {
            k: v.tolist()
            for k, v in peer.get_state_dict().items()
        },
    }


SUPPORTED_ATTACKS = ("none", "label_flipping", "sign_flipping", "scaling", "gaussian_noise")


def _compute_update_norm(initial_state: Dict[str, torch.Tensor], final_state: Dict[str, torch.Tensor]) -> float:
    """Compute the L2 norm of the model update delta = W_local - W_t."""
    sq_sum = 0.0
    for key, w_after in final_state.items():
        diff = (w_after - initial_state[key]).float()
        sq_sum += float(torch.sum(diff * diff).item())
    return math.sqrt(sq_sum)


def _apply_sign_flipping_attack(
    peer: Peer,
    initial_state: Dict[str, torch.Tensor],
) -> None:
    """Reverse the peer's post-training model update: DeltaW_mal = -DeltaW."""
    trained_state = peer.get_state_dict()
    poisoned_state = {
        key: initial_state[key] - (w_local - initial_state[key])
        for key, w_local in trained_state.items()
    }
    peer.load_state_dict(poisoned_state)


def _apply_scaling_attack(
    peer: Peer,
    initial_state: Dict[str, torch.Tensor],
    scale: float = 10.0,
) -> None:
    """Scale the peer's post-training model update: DeltaW_mal = c * DeltaW."""
    trained_state = peer.get_state_dict()
    poisoned_state = {
        key: initial_state[key] + scale * (w_local - initial_state[key])
        for key, w_local in trained_state.items()
    }
    peer.load_state_dict(poisoned_state)


def _apply_gaussian_noise_attack(
    peer: Peer,
    noise_std: float = 0.5,
) -> None:
    """Add zero-mean Gaussian noise to the peer's local weights: DeltaW_mal = DeltaW + eps."""
    trained_state = peer.get_state_dict()
    poisoned_state = {}
    for key, w_local in trained_state.items():
        if w_local.is_floating_point():
            poisoned_state[key] = w_local + torch.randn_like(w_local) * noise_std
        else:
            poisoned_state[key] = w_local
    peer.load_state_dict(poisoned_state)


# --------------------------------------------------
# RESET MODEL TO SHARED INITIAL WEIGHTS
# --------------------------------------------------

@app.post("/reset")
def reset_model() -> Dict[str, Any]:
    global _training_lock
    if _training_lock:
        raise HTTPException(status_code=429, detail="Cannot reset while training is in progress")
    peer = app.state.peer
    peer.reset_model()
    return {"status": "ok", "peer_id": PEER_ID, "reset": True}


# --------------------------------------------------
# LOCAL TRAINING WITH POISONING ATTACK OPTION
# --------------------------------------------------

@app.post("/train")
def local_train(
    strategy: Optional[str] = Query(
        default=None,
        description="Partition strategy: 'iid' or 'non_iid'",
    ),
    attack_type: Optional[str] = Query(
        default=None,
        description="Attack type: none, label_flipping, sign_flipping",
    ),
    malicious_peer_id: Optional[int] = Query(
        default=None,
        description="1-based peer ID targeted by the poisoning attack",
    ),
) -> Dict[str, Any]:

    global _training_lock

    if _training_lock:
        raise HTTPException(
            status_code=429,
            detail="Training already in progress on this peer",
        )

    _training_lock = True

    try:
        peer = app.state.peer
        active_strategy = strategy or PARTITION_STRATEGY

        # Get the peer's original MNIST partition
        dataset = get_peer_dataset(
            peer_id=peer.peer_id,
            strategy=active_strategy,
        )

        # Resolve attack configuration (request query params override container env vars)
        active_attack = (
            attack_type if attack_type is not None else os.getenv("ATTACK_TYPE", "none")
        ).lower()
        if active_attack not in SUPPORTED_ATTACKS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported attack_type {active_attack!r}; expected one of {SUPPORTED_ATTACKS}",
            )

        active_malicious_id = (
            malicious_peer_id
            if malicious_peer_id is not None
            else int(os.getenv("MALICIOUS_PEER_ID", "6"))
        )

        is_target_malicious = peer.peer_id == active_malicious_id and active_attack != "none"
        attack_applied = False

        # Snapshot round-start weights W_t so we can compute DeltaW and apply update attacks
        initial_state = peer.get_state_dict()

        # Apply data-level poisoning (label flipping) before training
        if is_target_malicious and active_attack == "label_flipping":
            dataset = LabelFlippingDataset(dataset)
            attack_applied = True
            logger.warning("LABEL FLIPPING ATTACK ENABLED ON PEER %d", peer.peer_id)

        # Create DataLoader
        train_loader = make_dataloader(
            dataset,
            batch_size=BATCH_SIZE,
        )

        # Train the existing CNN model
        history = train_model(
            model=peer.model,
            train_loader=train_loader,
            epochs=LOCAL_EPOCHS,
            device=peer.device,
        )

        # Apply post-training update poisoning attacks
        if is_target_malicious and active_attack == "sign_flipping":
            _apply_sign_flipping_attack(peer=peer, initial_state=initial_state)
            attack_applied = True
            logger.warning("SIGN FLIPPING ATTACK APPLIED ON PEER %d", peer.peer_id)
        elif is_target_malicious and active_attack == "scaling":
            _apply_scaling_attack(peer=peer, initial_state=initial_state, scale=10.0)
            attack_applied = True
            logger.warning("SCALING ATTACK (c=10) APPLIED ON PEER %d", peer.peer_id)
        elif is_target_malicious and active_attack == "gaussian_noise":
            _apply_gaussian_noise_attack(peer=peer, noise_std=0.5)
            attack_applied = True
            logger.warning("GAUSSIAN NOISE ATTACK (std=0.5) APPLIED ON PEER %d", peer.peer_id)

        update_norm = _compute_update_norm(initial_state, peer.get_state_dict())

        return {
            "status": "ok",
            "peer_id": PEER_ID,
            "strategy": active_strategy,
            "attack_type": active_attack,
            "malicious_peer_id": active_malicious_id,
            "attack_applied": attack_applied,
            "update_norm": update_norm,
            "num_samples": len(dataset),
            "message": "Local training completed",
            "local_epochs": LOCAL_EPOCHS,
            "history": history,
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.error(
            "Local training failed on peer %d: %s",
            PEER_ID,
            e,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Local training failed: {e}",
        )

    finally:
        _training_lock = False


# --------------------------------------------------
# RECEIVE MODEL FROM ANOTHER PEER
# --------------------------------------------------

@app.post("/model")
def receive_model(
    exchange: ModelExchangeRequest,
) -> Dict[str, Any]:

    peer = app.state.peer

    peer.load_state_dict(exchange.state_dict)

    return {
        "status": "ok",
        "peer_id": PEER_ID,
        "loaded": True,
    }


# --------------------------------------------------
# LEADER AGGREGATION
# --------------------------------------------------

@app.post("/aggregate")
def leader_aggregate(
    req: Optional[AggregateRequest] = None,
) -> Dict[str, Any]:

    peer = app.state.peer

    participants = (
        req.participants
        if req and req.participants
        else list(range(1, NUM_PARTIES + 1))
    )

    try:
        aggregated = run_aggregation_round(
            coordinator=peer,
            participants=participants,
        )

        return {
            "status": "ok",
            "leader_peer_id": PEER_ID,
            "participants": participants,
            "num_parameters": len(aggregated),
        }

    except Exception as e:
        logger.error(
            "Leader aggregation failed on peer %d: %s",
            PEER_ID,
            e,
        )

        raise HTTPException(
            status_code=500,
            detail=f"Leader aggregation failed: {e}",
        )
