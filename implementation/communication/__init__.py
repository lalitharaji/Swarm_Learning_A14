"""Peer-to-peer communication layer (Stage 4 implemented: HTTP P2P endpoints + client)."""

from communication.p2p_client import fetch_model, peer_base_url, send_model, send_state_dict

__all__ = [
    "fetch_model",
    "peer_base_url",
    "send_model",
    "send_state_dict",
]
