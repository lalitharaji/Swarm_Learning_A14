"""Contribution-Aware Multi-Factor Trust Mechanism and Leave-One-Out (LOO) Evaluation.

Implements the mathematical formulation from the project specification:
- F4:  Update vector DeltaW_i = W_i^loc - W_t
- F6:  Update magnitude M_i = ||DeltaW_i||_2 (normalized to [0, 1])
- F7/8: Cosine similarity S_i (mapped to [0, 1])
- F12: Validation performance V_i on common validation set V
- F19: Historical behaviour H_i^t = beta * H_i^(t-1) + (1 - beta) * T_i^(t-1)
- F15: Preliminary trust T_i^pre = w_s*S_i + w_m*M_i + w_v*V_i + w_h*H_i
- F13: Leave-One-Out (LOO) contribution using Accuracy, Precision, Recall, and F1-score
- F16: Min-max normalized LOO score L_i
- F17: Final trust T_i = lambda * T_i^pre + (1 - lambda) * L_i
- F18: Trust-weighted aggregation a_i = (n_i * T_i) / sum_j(n_j * T_j)
- F14/23: Detector metrics (Detection Rate / Recall, Precision, F1-score, FPR) at threshold 0.70
- Trust-filtered, trust-weighted leader election
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from models.cnn import BasicCNN


DEFENSE_MODES = ("multi_factor", "fedavg", "similarity_only", "loo_only")


def _to_tensor_dict(state_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    return {
        k: (v.detach().clone().float() if isinstance(v, torch.Tensor) else torch.tensor(v, dtype=torch.float32))
        for k, v in state_dict.items()
    }


def _to_list_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, Any]:
    return {k: v.detach().cpu().tolist() for k, v in state_dict.items()}


def compute_update_dict(
    local_state: Dict[str, Any],
    base_state: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    """F4: Compute DeltaW_i = W_i^loc - W_t."""
    loc = _to_tensor_dict(local_state)
    base = _to_tensor_dict(base_state)
    return {k: loc[k] - base[k] for k in base}


def flatten_tensor_dict(tensor_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Flatten all tensors in a state dict into a single 1-D float32 vector."""
    parts = [tensor_dict[k].reshape(-1).float() for k in sorted(tensor_dict.keys())]
    return torch.cat(parts, dim=0)


def weighted_aggregate_updates(
    base_state: Dict[str, torch.Tensor],
    updates: Dict[int, Dict[str, torch.Tensor]],
    weights: Dict[int, float],
) -> Dict[str, torch.Tensor]:
    """F10/F18: W_{t+1} = W_t + sum_i a_i * DeltaW_i."""
    keys = sorted(base_state.keys())
    aggregated: Dict[str, torch.Tensor] = {}
    for k in keys:
        acc = base_state[k].clone().float()
        for pid, w in weights.items():
            if w != 0.0 and pid in updates and k in updates[pid]:
                acc = acc + float(w) * updates[pid][k]
        aggregated[k] = acc
    return aggregated


def evaluate_classification_metrics(
    state_dict: Dict[str, Any],
    val_loader: DataLoader,
    device: Optional[torch.device] = None,
    num_classes: int = 10,
) -> Dict[str, float]:
    """Evaluate Accuracy, Macro Precision, Macro Recall, and Macro F1-score on validation set V."""
    if device is None:
        device = torch.device("cpu")

    model = BasicCNN()
    model.load_state_dict(_to_tensor_dict(state_dict))
    model.to(device)
    model.eval()

    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            for t, p in zip(labels.tolist(), predicted.tolist()):
                confusion[t][p] += 1
                total += 1
                if t == p:
                    correct += 1

    accuracy = (correct / total) if total > 0 else 0.0

    precisions: List[float] = []
    recalls: List[float] = []
    f1s: List[float] = []

    for c in range(num_classes):
        tp = confusion[c][c]
        fp = sum(confusion[r][c] for r in range(num_classes) if r != c)
        fn = sum(confusion[c][col] for col in range(num_classes) if col != c)
        support = tp + fn
        pred_count = tp + fp
        if support == 0 and pred_count == 0:
            continue
        prec = (tp / pred_count) if pred_count > 0 else 0.0
        rec = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    macro_precision = sum(precisions) / len(precisions) if precisions else 0.0
    macro_recall = sum(recalls) / len(recalls) if recalls else 0.0
    macro_f1 = sum(f1s) / len(f1s) if f1s else 0.0

    return {
        "accuracy": accuracy,
        "precision": macro_precision,
        "recall": macro_recall,
        "f1": macro_f1,
    }


def compute_magnitude_factors(
    updates_flat: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """F6: Raw L2 norms M_i and normalized factors M_tilde_i in [0, 1]."""
    raw_norms = {pid: float(torch.linalg.vector_norm(vec, ord=2).item()) for pid, vec in updates_flat.items()}
    sorted_vals = sorted(raw_norms.values())
    n = len(sorted_vals)
    if n == 0:
        return {}, {}
    median_norm = sorted_vals[n // 2] if n % 2 == 1 else 0.5 * (sorted_vals[n // 2 - 1] + sorted_vals[n // 2])
    eps = 1e-8
    norm_factors = {
        pid: min(1.0, (median_norm + eps) / (norm_val + eps))
        for pid, norm_val in raw_norms.items()
    }
    return raw_norms, norm_factors


def compute_similarity_factors(
    updates_flat: Dict[int, torch.Tensor],
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """F7/F8: Mean pairwise cosine similarity S_i in [-1, 1] and mapped S_tilde_i in [0, 1]."""
    pids = sorted(updates_flat.keys())
    if len(pids) <= 1:
        return {pid: 1.0 for pid in pids}, {pid: 1.0 for pid in pids}

    eps = 1e-12
    raw_sim: Dict[int, float] = {}
    for pid in pids:
        vi = updates_flat[pid]
        ni = float(torch.linalg.vector_norm(vi, ord=2).item())
        cos_vals: List[float] = []
        for other in pids:
            if other == pid:
                continue
            vj = updates_flat[other]
            nj = float(torch.linalg.vector_norm(vj, ord=2).item())
            if ni < eps or nj < eps:
                cos_vals.append(0.0)
            else:
                cos_vals.append(float(torch.dot(vi, vj).item() / (ni * nj)))
        raw_sim[pid] = sum(cos_vals) / len(cos_vals)

    mapped_sim = {pid: max(0.0, min(1.0, (val + 1.0) / 2.0)) for pid, val in raw_sim.items()}
    return raw_sim, mapped_sim


def compute_loo_contributions(
    base_state: Dict[str, torch.Tensor],
    updates: Dict[int, Dict[str, torch.Tensor]],
    sample_counts: Dict[int, int],
    val_loader: DataLoader,
    device: Optional[torch.device] = None,
) -> Tuple[Dict[int, Dict[str, float]], Dict[int, float], Dict[str, float]]:
    """F13 & F16: Leave-One-Out contribution using Accuracy, Precision, Recall, and F1-score.

    For each peer i:
        LOO_metric(i) = metric(N) - metric(N \\ {i})
        LOO_composite(i) = mean(LOO_acc(i), LOO_prec(i), LOO_rec(i), LOO_f1(i))
        L_i = min-max normalized LOO_composite(i) in [0, 1] (0.5 fallback if range == 0).
    """
    pids = sorted(updates.keys())
    total_n = sum(sample_counts.get(pid, 1) for pid in pids) or len(pids)
    full_weights = {pid: sample_counts.get(pid, 1) / total_n for pid in pids}

    full_model_state = weighted_aggregate_updates(base_state, updates, full_weights)
    full_metrics = evaluate_classification_metrics(full_model_state, val_loader, device=device)

    loo_details: Dict[int, Dict[str, float]] = {}
    for pid in pids:
        rem_pids = [p for p in pids if p != pid]
        rem_total = sum(sample_counts.get(p, 1) for p in rem_pids) or len(rem_pids)
        rem_weights = {p: sample_counts.get(p, 1) / rem_total for p in rem_pids}
        loo_state = weighted_aggregate_updates(base_state, updates, rem_weights)
        loo_metrics = evaluate_classification_metrics(loo_state, val_loader, device=device)

        d_acc = full_metrics["accuracy"] - loo_metrics["accuracy"]
        d_prec = full_metrics["precision"] - loo_metrics["precision"]
        d_rec = full_metrics["recall"] - loo_metrics["recall"]
        d_f1 = full_metrics["f1"] - loo_metrics["f1"]
        composite = 0.25 * (d_acc + d_prec + d_rec + d_f1)

        loo_details[pid] = {
            "loo_accuracy": d_acc,
            "loo_precision": d_prec,
            "loo_recall": d_rec,
            "loo_f1": d_f1,
            "loo_composite": composite,
            "excl_accuracy": loo_metrics["accuracy"],
            "excl_precision": loo_metrics["precision"],
            "excl_recall": loo_metrics["recall"],
            "excl_f1": loo_metrics["f1"],
        }

    comp_vals = [loo_details[pid]["loo_composite"] for pid in pids]
    min_c = min(comp_vals)
    max_c = max(comp_vals)
    span = max_c - min_c
    if span < 1e-12:
        norm_loo = {pid: 0.5 for pid in pids}
    else:
        norm_loo = {pid: (loo_details[pid]["loo_composite"] - min_c) / span for pid in pids}

    return loo_details, norm_loo, full_metrics


def compute_detector_metrics(
    trust_scores: Dict[int, float],
    malicious_peer_ids: Sequence[int],
    threshold: float = 0.55,
) -> Dict[str, Any]:
    """F14 & F23: Flag peer i if T_i < threshold; compute DR (Recall), Precision, F1, FPR."""
    mal_set = set(malicious_peer_ids)
    tp = fp = tn = fn = 0
    flagged: List[int] = []

    for pid, score in sorted(trust_scores.items()):
        is_flagged = score < threshold
        if is_flagged:
            flagged.append(pid)
        is_mal = pid in mal_set
        if is_flagged and is_mal:
            tp += 1
        elif is_flagged and not is_mal:
            fp += 1
        elif not is_flagged and is_mal:
            fn += 1
        else:
            tn += 1

    dr = (tp / (tp + fn)) if (tp + fn) > 0 else None
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else None
    f1 = (
        (2.0 * precision * dr / (precision + dr))
        if (precision is not None and dr is not None and (precision + dr) > 0)
        else (0.0 if (tp + fn) > 0 else None)
    )
    fpr = (fp / (fp + tn)) if (fp + tn) > 0 else 0.0

    return {
        "threshold": threshold,
        "flagged_peers": flagged,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "detection_rate": dr,
        "recall": dr,
        "precision": precision,
        "f1_score": f1,
        "fpr": fpr,
    }


def select_trust_leader(
    peer_ids: Sequence[int],
    trust_scores: Optional[Dict[int, float]],
    threshold: float = 0.55,
    top_k: int = 3,
    rng: Optional[random.Random] = None,
) -> Tuple[int, List[int], Dict[int, float]]:
    """Trust-Filtered, Top-K Highest-Trust Leader Election.

    Only peers meeting `trust >= threshold` and ranking in the top `top_k`
    highest trust scores are eligible; among them, a leader is sampled
    proportionally to trust score.

    Returns:
        (selected_leader_id, eligible_peer_ids, selection_probabilities)
    """
    pids = list(peer_ids)
    if not trust_scores:
        prob = {pid: 1.0 / len(pids) for pid in pids}
        chosen = (rng or random).choice(pids)
        return chosen, pids, prob

    above_thresh = [pid for pid in pids if trust_scores.get(pid, 1.0) >= threshold]
    pool = above_thresh if above_thresh else list(pids)

    # Sort descending by trust score and keep only the top_k highest-trust peers
    # (unless all peers in pool are tied at the exact same trust score, e.g. Round 1 init)
    ranked = sorted(pool, key=lambda pid: trust_scores.get(pid, 1.0), reverse=True)
    distinct_scores = {round(float(trust_scores.get(pid, 1.0)), 6) for pid in ranked}
    if len(distinct_scores) > 1 and top_k > 0 and len(ranked) > top_k:
        eligible = ranked[:top_k]
    else:
        eligible = ranked

    total_t = sum(max(1e-6, trust_scores.get(pid, 1.0)) for pid in eligible)
    probs = {
        pid: (max(1e-6, trust_scores.get(pid, 1.0)) / total_t if pid in eligible else 0.0)
        for pid in pids
    }

    r = (rng or random).random()
    cumulative = 0.0
    chosen = eligible[-1]
    for pid in eligible:
        cumulative += probs[pid]
        if r <= cumulative:
            chosen = pid
            break
    return chosen, eligible, probs


@dataclass
class TrustConfig:
    ws: float = 0.15
    wm: float = 0.20
    wv: float = 0.25
    wh: float = 0.40
    beta: float = 0.85
    lam: float = 0.30
    threshold: float = 0.55
    loo_interval: int = 5
    max_weight: float = 0.30
    consecutive_flag_limit: int = 2
    severe_trust_floor: float = 0.30
    weight_smoothing: float = 0.30


def _cap_and_normalize_weights(
    raw_weights: Dict[int, float],
    max_weight: float = 0.30,
) -> Dict[int, float]:
    """Normalize weights to sum to 1.0 while capping any single peer at `max_weight`."""
    active = [pid for pid, w in raw_weights.items() if w > 0.0]
    if not active:
        return {pid: 0.0 for pid in raw_weights}

    # Ensure cap is feasible when fewer than ceil(1 / max_weight) peers are active
    effective_cap = max(max_weight, 1.0 / len(active) + 1e-9) if len(active) * max_weight < 1.0 - 1e-9 else max_weight

    total = sum(raw_weights[pid] for pid in active)
    weights = {pid: (raw_weights[pid] / total if pid in active else 0.0) for pid in raw_weights}

    capped: set[int] = set()
    for _ in range(len(active)):
        over = [pid for pid in active if pid not in capped and weights[pid] > effective_cap + 1e-12]
        if not over:
            break
        for pid in over:
            weights[pid] = effective_cap
            capped.add(pid)
        remaining_budget = max(0.0, 1.0 - sum(weights[pid] for pid in capped))
        uncapped = [pid for pid in active if pid not in capped]
        if not uncapped:
            break
        uncapped_sum = sum(raw_weights[pid] for pid in uncapped)
        if uncapped_sum > 0.0:
            for pid in uncapped:
                weights[pid] = remaining_budget * (raw_weights[pid] / uncapped_sum)
        else:
            even = remaining_budget / len(uncapped)
            for pid in uncapped:
                weights[pid] = even

    return weights


@dataclass
class TrustTracker:
    """Maintains per-peer EMA history and executes multi-factor trust + LOO per round."""

    peer_ids: List[int]
    config: TrustConfig = field(default_factory=TrustConfig)
    history: Dict[int, float] = field(default_factory=dict)
    prev_trust: Dict[int, float] = field(default_factory=dict)
    consecutive_low_trust: Dict[int, int] = field(default_factory=dict)
    prev_weights: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.history = {pid: 1.0 for pid in self.peer_ids}
        self.prev_trust = {pid: 1.0 for pid in self.peer_ids}
        self.consecutive_low_trust = {pid: 0 for pid in self.peer_ids}
        n = len(self.peer_ids) or 1
        self.prev_weights = {pid: 1.0 / n for pid in self.peer_ids}

    def evaluate_round(
        self,
        round_num: int,
        total_rounds: int,
        base_state: Dict[str, Any],
        local_states: Dict[int, Dict[str, Any]],
        sample_counts: Dict[int, int],
        val_loader: Optional[DataLoader],
        defense_mode: str = "multi_factor",
        malicious_peer_ids: Sequence[int] = (),
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """Compute trust factors, selective/periodic LOO, weights, aggregated model, and detector metrics."""
        if defense_mode not in DEFENSE_MODES:
            raise ValueError(f"Unsupported defense_mode {defense_mode!r}; expected one of {DEFENSE_MODES}")

        base_tensors = _to_tensor_dict(base_state)
        updates = {pid: compute_update_dict(local_states[pid], base_tensors) for pid in self.peer_ids}
        updates_flat = {pid: flatten_tensor_dict(updates[pid]) for pid in self.peer_ids}

        # F6 & F7/8
        raw_norms, mag_factors = compute_magnitude_factors(updates_flat)
        raw_sims, sim_factors = compute_similarity_factors(updates_flat)

        # F19: History EMA H_i^t = beta * H_i^(t-1) + (1 - beta) * T_i^(t-1)
        if round_num > 1:
            for pid in self.peer_ids:
                self.history[pid] = (
                    self.config.beta * self.history[pid]
                    + (1.0 - self.config.beta) * self.prev_trust[pid]
                )

        # F12: Validation performance V_i on common validation set V (median-normalized for Non-IID fairness)
        val_factors: Dict[int, float] = {}
        val_metrics_per_peer: Dict[int, Dict[str, float]] = {}
        if val_loader is not None and defense_mode in ("multi_factor", "loo_only"):
            raw_val_accs: Dict[int, float] = {}
            for pid in self.peer_ids:
                m = evaluate_classification_metrics(local_states[pid], val_loader, device=device)
                raw_val_accs[pid] = m["accuracy"]
                val_metrics_per_peer[pid] = m
            sorted_accs = sorted(raw_val_accs.values())
            n_acc = len(sorted_accs)
            median_acc = (
                sorted_accs[n_acc // 2]
                if n_acc % 2 == 1
                else 0.5 * (sorted_accs[n_acc // 2 - 1] + sorted_accs[n_acc // 2])
            )
            eps_v = 1e-6
            for pid in self.peer_ids:
                val_factors[pid] = min(1.0, (raw_val_accs[pid] + eps_v) / (median_acc + eps_v))
        else:
            for pid in self.peer_ids:
                val_factors[pid] = 1.0
                val_metrics_per_peer[pid] = {"accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}

        # F15: Preliminary trust T_i^pre
        t_pre: Dict[int, float] = {}
        for pid in self.peer_ids:
            t_pre[pid] = (
                self.config.ws * sim_factors[pid]
                + self.config.wm * mag_factors[pid]
                + self.config.wv * val_factors[pid]
                + self.config.wh * self.history[pid]
            )

        # Determine whether to run LOO (periodic + selective/adaptive trigger)
        loo_triggered = False
        loo_reason = "skipped"
        if val_loader is not None:
            if defense_mode == "loo_only":
                loo_triggered = True
                loo_reason = "loo_only_mode"
            elif defense_mode == "multi_factor":
                if round_num % self.config.loo_interval == 0:
                    loo_triggered = True
                    loo_reason = f"periodic_K={self.config.loo_interval}"
                elif total_rounds < self.config.loo_interval and round_num == total_rounds:
                    loo_triggered = True
                    loo_reason = "final_round_short_run"
                else:
                    # Selective LOO triggers: low T_pre, high signal disagreement, or norm spike
                    for pid in self.peer_ids:
                        sigs = [sim_factors[pid], mag_factors[pid], val_factors[pid], self.history[pid]]
                        mean_s = sum(sigs) / 4.0
                        std_s = math.sqrt(sum((s - mean_s) ** 2 for s in sigs) / 4.0)
                        if t_pre[pid] < self.config.threshold:
                            loo_triggered = True
                            loo_reason = f"selective_low_trust(P0{pid})"
                            break
                        if std_s > 0.22:
                            loo_triggered = True
                            loo_reason = f"selective_signal_disagreement(P0{pid})"
                            break
                        if mag_factors[pid] < 0.45:
                            loo_triggered = True
                            loo_reason = f"selective_magnitude_spike(P0{pid})"
                            break

        loo_details: Dict[int, Dict[str, float]] = {}
        norm_loo: Dict[int, Optional[float]] = {pid: None for pid in self.peer_ids}
        full_val_metrics: Optional[Dict[str, float]] = None

        if loo_triggered and val_loader is not None:
            loo_details, norm_loo_vals, full_val_metrics = compute_loo_contributions(
                base_tensors, updates, sample_counts, val_loader, device=device
            )
            norm_loo = {pid: float(norm_loo_vals[pid]) for pid in self.peer_ids}

        # F17 & F20: Final trust score T_i according to defense_mode
        final_trust: Dict[int, float] = {}
        for pid in self.peer_ids:
            if defense_mode == "fedavg":
                final_trust[pid] = 1.0
            elif defense_mode == "similarity_only":
                final_trust[pid] = sim_factors[pid]
            elif defense_mode == "loo_only":
                final_trust[pid] = norm_loo[pid] if norm_loo[pid] is not None else 0.5
            else:
                if loo_triggered and norm_loo[pid] is not None:
                    final_trust[pid] = (
                        self.config.lam * t_pre[pid] + (1.0 - self.config.lam) * norm_loo[pid]
                    )
                else:
                    final_trust[pid] = t_pre[pid]

        self.prev_trust = dict(final_trust)

        # F18: Progressive penalty, weight smoothing, and max-weight cap (<= 30%)
        for pid in self.peer_ids:
            if final_trust[pid] < self.config.threshold:
                self.consecutive_low_trust[pid] = self.consecutive_low_trust.get(pid, 0) + 1
            else:
                self.consecutive_low_trust[pid] = 0

        if defense_mode == "fedavg":
            eff_counts = {
                pid: float(sample_counts.get(pid, 1))
                for pid in self.peer_ids
            }
            total_eff = sum(eff_counts.values()) or 1.0
            agg_weights = {pid: eff_counts[pid] / total_eff for pid in self.peer_ids}
        else:
            quarantined = {
                pid
                for pid in self.peer_ids
                if self.consecutive_low_trust[pid] >= self.config.consecutive_flag_limit
                or final_trust[pid] < self.config.severe_trust_floor
            }
            active_pids = [pid for pid in self.peer_ids if pid not in quarantined]
            if not active_pids:
                active_pids = list(self.peer_ids)

            raw_eff = {
                pid: (
                    max(1e-6, float(sample_counts.get(pid, 1)) * max(1e-6, final_trust[pid]))
                    if pid in active_pids
                    else 0.0
                )
                for pid in self.peer_ids
            }
            base_weights = _cap_and_normalize_weights(raw_eff, max_weight=self.config.max_weight)

            if round_num > 1 and self.config.weight_smoothing > 0.0:
                s = self.config.weight_smoothing
                smoothed = {
                    pid: (
                        ((1.0 - s) * base_weights[pid] + s * self.prev_weights.get(pid, base_weights[pid]))
                        if pid in active_pids
                        else 0.0
                    )
                    for pid in self.peer_ids
                }
                agg_weights = _cap_and_normalize_weights(smoothed, max_weight=self.config.max_weight)
            else:
                agg_weights = base_weights

        self.prev_weights = dict(agg_weights)

        aggregated_tensors = weighted_aggregate_updates(base_tensors, updates, agg_weights)
        aggregated_state = _to_list_dict(aggregated_tensors)

        detector_metrics = compute_detector_metrics(
            final_trust, malicious_peer_ids=malicious_peer_ids, threshold=self.config.threshold
        )

        peer_reports = {
            str(pid): {
                "peer_id": pid,
                "similarity_raw": raw_sims[pid],
                "similarity_factor": sim_factors[pid],
                "magnitude_raw": raw_norms[pid],
                "magnitude_factor": mag_factors[pid],
                "validation_factor": val_factors[pid],
                "validation_metrics": val_metrics_per_peer[pid],
                "history_factor": self.history[pid],
                "t_pre": t_pre[pid],
                "loo_norm": norm_loo[pid],
                "loo_details": loo_details.get(pid),
                "trust_score": final_trust[pid],
                "aggregation_weight": agg_weights[pid],
                "flagged": final_trust[pid] < self.config.threshold,
            }
            for pid in self.peer_ids
        }

        return {
            "round": round_num,
            "defense_mode": defense_mode,
            "loo_executed": loo_triggered,
            "loo_reason": loo_reason,
            "full_val_metrics": full_val_metrics,
            "trust_scores": final_trust,
            "aggregation_weights": agg_weights,
            "detector_metrics": detector_metrics,
            "peers": peer_reports,
            "aggregated_state_dict": aggregated_state,
        }
