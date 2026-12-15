"""MNIST dataset loading and partitioning for Swarm Learning peers."""

from typing import List, Optional

from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from config.swarm_config import MNIST_ROOT, NUM_PARTIES, PARTITION_STRATEGY


def get_mnist_dataset(root: str = MNIST_ROOT, train: bool = True) -> Dataset:
    """Download (if needed) and return the MNIST dataset.

    - train=True  -> 60,000 training images (partitioned across peers)
    - train=False -> 10,000 test images (common evaluation set)
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    return datasets.MNIST(root=root, train=train, download=True, transform=transform)


def get_test_dataset(root: str = MNIST_ROOT) -> Dataset:
    """Common test dataset held by every peer for global model evaluation."""
    return get_mnist_dataset(root=root, train=False)


def _split_iid(num_samples: int, num_partitions: int) -> List[List[int]]:
    """Interleaved-free, contiguous split -> each partition sees all classes (IID)."""
    base, remainder = divmod(num_samples, num_partitions)
    splits: List[List[int]] = []
    start = 0
    for i in range(num_partitions):
        size = base + (1 if i < remainder else 0)
        splits.append(list(range(start, start + size)))
        start += size
    return splits


def _split_non_iid(dataset: Dataset, num_partitions: int) -> List[List[int]]:
    """Label-based ownership split -> partitions own whole digit groups (Non-IID)."""
    by_label: dict = {label: [] for label in range(10)}
    for idx, label in enumerate(dataset.targets):
        by_label[int(label)].append(idx)

    partitions: List[List[int]] = [[] for _ in range(num_partitions)]
    for label in sorted(by_label):
        partitions[label % num_partitions].extend(sorted(by_label[label]))
    return partitions


def partition_dataset(
    dataset: Dataset,
    num_partitions: int = NUM_PARTIES,
    strategy: str = PARTITION_STRATEGY,
) -> List[List[int]]:
    """Split a dataset's indices into per-peer partitions.

    Args:
        dataset: The full training dataset.
        num_partitions: Number of peers (default 6).
        strategy: "iid" -> identical distribution across partitions.
                  "non_iid" -> label-based ownership (skewed distributions).

    Returns:
        List of index lists; element `i` is the index list of partition `i`.
    """
    if strategy == "iid":
        return _split_iid(len(dataset), num_partitions)
    if strategy == "non_iid":
        return _split_non_iid(dataset, num_partitions)
    raise ValueError(f"Unknown partition strategy: {strategy!r}")


def get_peer_dataset(
    peer_id: int,
    dataset: Optional[Dataset] = None,
    strategy: str = PARTITION_STRATEGY,
    num_partitions: int = NUM_PARTIES,
) -> Subset:
    """Return the training subset assigned to `peer_id` (1-based peer numbering)."""
    if dataset is None:
        dataset = get_mnist_dataset()
    splits = partition_dataset(dataset, num_partitions=num_partitions, strategy=strategy)
    return Subset(dataset, splits[peer_id - 1])


def make_dataloader(dataset: Dataset, batch_size: int = 64, shuffle: bool = True) -> DataLoader:
    """Create a standard shuffled batch DataLoader for local training."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
