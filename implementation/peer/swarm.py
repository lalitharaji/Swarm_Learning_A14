import logging

import torch

from config.swarm_config import PEER_ID, PEER_PORT
from models.cnn import BasicCNN

logger = logging.getLogger("peer.swarm")


class Peer:
    """Represents a single Swarm Learning peer node.

    Stage 1 responsibility: initialize the peer with its unique ID and its
    own instance of the (identical) CNN model.

    Later stages will add: local data partitioning, local training,
    parameter exchange and decentralized aggregation.
    """

    def __init__(self, peer_id: int = PEER_ID, port: int = PEER_PORT) -> None:
        self.peer_id = peer_id
        self.port = port

        # Fixed seed so every peer starts from the SAME common initial model.
        torch.manual_seed(42)
        self.model = BasicCNN()
        self.model.apply(self._init_weights)
        self.device = torch.device("cpu")

        logger.info("Peer %d initialized with CNN on device %s", self.peer_id, self.device)

    @staticmethod
    def _init_weights(module: torch.nn.Module) -> None:
        if isinstance(module, torch.nn.Conv2d):
            torch.nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)
        elif isinstance(module, torch.nn.Linear):
            torch.nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0)

    def reset_model(self) -> None:
        """Re-initialize the CNN model to the shared starting weights."""
        torch.manual_seed(42)
        self.model = BasicCNN()
        self.model.apply(self._init_weights)
        logger.info("Peer %d model reset to shared initial weights", self.peer_id)

    def get_state_dict(self) -> dict:
        """Return a copy of the current model parameters as a plain dict."""
        return {
            key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()
        }

    def load_state_dict(self, state_dict: dict) -> None:
        """Load model parameters (e.g. received from another peer / aggregator).

        Accepts native tensors or JSON-friendly nested lists (as received over HTTP).
        """
        converted = {
            key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
            for key, value in state_dict.items()
        }
        self.model.load_state_dict(converted)
