"""Dataset loading and partitioning (MNIST download + IID/Non-IID split)."""

from data.mnist import (
    get_mnist_dataset,
    get_peer_dataset,
    get_test_dataset,
    make_dataloader,
    partition_dataset,
)

__all__ = [
    "get_mnist_dataset",
    "get_peer_dataset",
    "get_test_dataset",
    "make_dataloader",
    "partition_dataset",
]
