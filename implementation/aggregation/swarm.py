"""Decentralized model aggregation logic for Swarm Learning."""

from typing import Callable, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from communication.p2p_client import fetch_model, send_state_dict
from config.swarm_config import COMMUNICATION_TIMEOUT_SECONDS
from models.cnn import BasicCNN, evaluate_model
from peer.swarm import Peer


def average_state_dicts(state_dicts: List[Dict]) -> Dict:
    """Swarm-style decentralized aggregation: element-wise average of model parameters.

    All peers run the identical CNN architecture, so parameter keys and shapes
    are compatible. The aggregated global model is the mean of the participating
    local model state dicts (simple swarm/FedAvg-style averaging).
    """
    if len(state_dicts) == 0:
        raise ValueError("Cannot aggregate an empty list of model state dicts.")

    keys = sorted(state_dicts[0].keys())
    averaged: Dict[str, list] = {}

    for key in keys:
        tensors = [
            torch.tensor(sd[key], dtype=torch.float32)
            for sd in state_dicts
            if key in sd
        ]
        if len(tensors) == 0:
            continue
        stacked = torch.stack(tensors, dim=0)
        averaged[key] = stacked.mean(dim=0).tolist()

    return averaged


def run_aggregation_round(
    coordinator: Peer,
    participants: List[int],
    fetch_model_fn: Callable[..., Dict] = fetch_model,
    send_state_dict_fn: Callable[..., bool] = send_state_dict,
    timeout: float = COMMUNICATION_TIMEOUT_SECONDS,
) -> Dict:
    """Run one decentralized aggregation round coordinated by `coordinator`.

    The coordinator (rotating per round in later stages) collects the current
    model state dicts of all participants — its own model plus models fetched
    over P2P from the other peers — averages them, and distributes the
    aggregated model back to every participating peer.
    """
    state_dicts: List[Dict] = []

    for pid in participants:
        if pid == coordinator.peer_id:
            state_dicts.append(coordinator.get_state_dict())
        else:
            remote_state = fetch_model_fn(pid, timeout=timeout)
            if remote_state:
                state_dicts.append(remote_state)

    aggregated = average_state_dicts(state_dicts)

    for pid in participants:
        if pid == coordinator.peer_id:
            coordinator.load_state_dict(aggregated)
        else:
            send_state_dict_fn(pid, aggregated, timeout=timeout)

    return aggregated


def run_swarm_round(
    coordinator: Peer,
    participants: List[Peer],
    local_train_fn: Callable[[Peer], Dict],
    fetch_model_fn: Callable[..., Dict] = fetch_model,
    send_state_dict_fn: Callable[..., bool] = send_state_dict,
    timeout: float = COMMUNICATION_TIMEOUT_SECONDS,
) -> Dict:
    """Run one full swarm round:
        1. Each participant trains locally (via local_train_fn).
        2. The coordinator exchanges and aggregates the trained models,
           then distributes the aggregated global model back.
    """
    histories: Dict[int, Dict] = {}
    for peer in participants:
        histories[peer.peer_id] = local_train_fn(peer)

    participant_ids = [peer.peer_id for peer in participants]
    aggregated = run_aggregation_round(
        coordinator, participant_ids, fetch_model_fn, send_state_dict_fn, timeout
    )

    return {
        "coordinator_peer_id": coordinator.peer_id,
        "histories": histories,
        "aggregated_state_dict": aggregated,
    }


def run_collaborative_rounds(
    peers: List[Peer],
    num_rounds: int,
    local_train_fn: Callable[[Peer], Dict],
) -> List[Dict]:
    """Run repeated collaborative training rounds.

    Each round: local training on each peer's partition -> decentralized
    aggregation (via a rotating round coordinator) -> distribution of the
    aggregated global model back to all peers.
    """
    results: List[Dict] = []
    for i in range(num_rounds):
        coordinator = peers[i % len(peers)]
        result = run_swarm_round(coordinator, peers, local_train_fn)
        result["round"] = i + 1
        results.append(result)
    return results


def evaluate_global_model(
    aggregated_state_dict: Dict,
    test_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> float:
    """Evaluate the final aggregated global model on the common MNIST test set."""
    if device is None:
        device = torch.device("cpu")
    model = BasicCNN()
    model.load_state_dict({
        key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
        for key, value in aggregated_state_dict.items()
    })
    model.to(device)
    return evaluate_model(model, test_loader, device)
