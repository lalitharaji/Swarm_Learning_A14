"""Decentralized model aggregation logic (swarm-style parameter averaging)."""

from aggregation.swarm import (
    average_state_dicts,
    evaluate_global_model,
    run_aggregation_round,
    run_collaborative_rounds,
    run_swarm_round,
)

__all__ = [
    "average_state_dicts",
    "evaluate_global_model",
    "run_aggregation_round",
    "run_collaborative_rounds",
    "run_swarm_round",
]
