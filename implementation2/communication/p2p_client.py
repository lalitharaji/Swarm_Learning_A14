"""Peer-to-peer communication client for Swarm Learning parameter exchange."""

from typing import Any

import requests

from config.swarm_config import COMMUNICATION_TIMEOUT_SECONDS
from peer.swarm import Peer


def peer_base_url(peer_id: int) -> str:
    """Base HTTP URL of a swarm peer on the shared Docker network."""
    return f"http://peer{peer_id}:8000"


def send_state_dict(
    target_peer_id: int,
    state_dict: dict,
    timeout: float = COMMUNICATION_TIMEOUT_SECONDS,
) -> bool:
    """Push a serialized model state dict to a remote peer via HTTP POST."""
    response = requests.post(
        url=f"{peer_base_url(target_peer_id)}/model",
        json={"state_dict": state_dict},
        timeout=timeout,
    )
    return response.status_code == 200


def send_model(
    peer: Peer,
    target_peer_id: int,
    timeout: float = COMMUNICATION_TIMEOUT_SECONDS,
) -> bool:
    """Serialize the local peer's model state dict and push it to a remote peer."""
    state_dict = {k: v.tolist() for k, v in peer.get_state_dict().items()}
    return send_state_dict(target_peer_id, state_dict, timeout=timeout)


def fetch_model(peer_id: int, timeout: float = COMMUNICATION_TIMEOUT_SECONDS) -> dict:
    """Fetch the model state dict currently held by a remote peer."""
    response = requests.get(url=f"{peer_base_url(peer_id)}/model", timeout=timeout)
    response.raise_for_status()
    payload = response.json()
    return payload.get("state_dict", {})
