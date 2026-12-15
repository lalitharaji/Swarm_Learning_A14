"""Basic CNN for MNIST classification (Swarm Learning global model)."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class BasicCNN(nn.Module):
    """A basic 2-layer CNN for 28x28 grayscale MNIST images.

    Architecture:
        1. Conv2D  (1 -> 32, kernel 3, padding 1)
        2. ReLU
        3. MaxPooling  (2x2)
        4. Conv2D  (32 -> 64, kernel 3, padding 1)
        5. ReLU
        6. MaxPooling  (2x2)
        7. Flatten
        8. Fully Connected Layer (3136 -> 128)
        9. Output Layer (128 -> 10 classes)
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_features=64 * 7 * 7, out_features=128)
        self.relu3 = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(in_features=128, out_features=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)
        return x


def train_model(
    model: BasicCNN,
    train_loader: DataLoader,
    epochs: int = 1,
    lr: float = 1e-3,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Local training loop: CrossEntropyLoss + Adam.

    Args:
        model: The CNN model to train.
        train_loader: DataLoader over the peer's MNIST partition.
        epochs: Number of local training epochs (configurable).
        lr: Learning rate for Adam.
        device: Device to train on (default CPU).

    Returns:
        Per-epoch history with training loss and training accuracy.
    """
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()

    history: dict = {"epoch_loss": [], "epoch_accuracy": []}

    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

        history["epoch_loss"].append(epoch_loss / total if total > 0 else 0.0)
        history["epoch_accuracy"].append(correct / total if total > 0 else 0.0)

    return history


def evaluate_model(
    model: BasicCNN,
    loader: DataLoader,
    device: torch.device = torch.device("cpu"),
) -> float:
    """Evaluate model accuracy on a dataset."""
    model.to(device)
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += images.size(0)

    return correct / total if total > 0 else 0.0
