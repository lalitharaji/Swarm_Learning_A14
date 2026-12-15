"""Central swarm learning configuration (overridable via environment variables)."""

import os

# --- Peer identity ---
PEER_ID = int(os.environ.get("PEER_ID", "1"))
PEER_PORT = int(os.environ.get("PEER_PORT", "8000"))

# --- Local training ---
LOCAL_EPOCHS = int(os.environ.get("LOCAL_EPOCHS", "1"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))

# --- Collaborative training ---
COMMUNICATION_ROUNDS = int(os.environ.get("COMMUNICATION_ROUNDS", "3"))
COMMUNICATION_TIMEOUT_SECONDS = float(os.environ.get("COMMUNICATION_TIMEOUT_SECONDS", "30"))

# --- Dataset ---
MNIST_ROOT = os.environ.get("MNIST_ROOT", "./data/mnist")
NUM_PARTIES = int(os.environ.get("NUM_PARTIES", "6"))
PARTITION_STRATEGY = os.environ.get("PARTITION_STRATEGY", "non_iid")  # "iid" or "non_iid"

# --- Experiment tracking ---
GLOBAL_EPOCH = 0
TEST_SPLIT = 0.1
RANDOM_SEED = 42
