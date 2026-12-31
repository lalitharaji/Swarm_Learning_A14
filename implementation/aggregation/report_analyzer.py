"""Log Analyzer & Automated Report Generator for Decentralized Swarm Learning.

Analyzes per-round and full-experiment telemetry logs, trust evaluations,
leader elections, and model metrics to produce structured JSON and Markdown
reports for every round and for the complete training session.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def analyze_logs(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Analyze structured telemetry log entries and extract counts & findings."""
    level_counts: Dict[str, int] = dict(Counter(entry.get("level", "info") for entry in logs))
    attack_events: List[Dict[str, Any]] = []
    error_events: List[Dict[str, Any]] = []
    trust_events: List[Dict[str, Any]] = []
    leader_events: List[Dict[str, Any]] = []

    for entry in logs:
        level = entry.get("level", "info")
        msg = str(entry.get("message", ""))
        upper = msg.upper()
        if level == "attack" or "POISONED" in upper or "COMPROMISED" in upper or "FLAGGED=[" in upper:
            attack_events.append(entry)
        if level == "error" or "FAILED" in upper:
            error_events.append(entry)
        if "TRUST EVAL" in upper or "LOO" in upper:
            trust_events.append(entry)
        if "ELECTED AS LEADER" in upper:
            leader_events.append(entry)

    if error_events:
        health_status = "ERROR"
    elif attack_events:
        # Check if any flagged peers were detected in trust evaluation
        flagged_detected = any("FLAGGED=[P" in str(e.get("message", "")).upper() for e in attack_events)
        health_status = "ATTACK_DETECTED_AND_MITIGATED" if flagged_detected else "ATTACK_DETECTED"
    else:
        health_status = "HEALTHY"

    return {
        "total_events": len(logs),
        "level_counts": level_counts,
        "attack_event_count": len(attack_events),
        "error_event_count": len(error_events),
        "trust_event_count": len(trust_events),
        "leader_event_count": len(leader_events),
        "health_status": health_status,
        "attack_events": attack_events[-25:],
        "error_events": error_events[-25:],
        "trust_events": trust_events[-25:],
        "leader_events": leader_events[-25:],
    }


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100:.2f}%"


def generate_round_report(
    *,
    round_num: int,
    total_rounds: int,
    leader_id: int,
    leader_election: Optional[Dict[str, Any]],
    strategy: str,
    defense_mode: str,
    attack_type: str,
    malicious_peer_id: Optional[int],
    train_results: Dict[int, Dict[str, Any]],
    trust_report: Optional[Dict[str, Any]],
    global_test_accuracy: Optional[float],
    prev_round_accuracy: Optional[float],
    avg_local_accuracy: float,
    avg_loss: Optional[float],
    duration_seconds: float,
    round_logs: List[Dict[str, Any]],
    verification_passed: bool,
) -> Dict[str, Any]:
    """Generate a structured log-analysis report for a single swarm round."""
    log_analysis = analyze_logs(round_logs)
    acc_delta = (
        (global_test_accuracy - prev_round_accuracy)
        if (global_test_accuracy is not None and prev_round_accuracy is not None)
        else None
    )

    anomalies: List[str] = []
    if attack_type != "none" and malicious_peer_id is not None:
        if leader_id == malicious_peer_id:
            anomalies.append(
                f"Compromised Peer 0{malicious_peer_id} ({attack_type}) was elected as Round Leader."
            )
        for pid, r in sorted(train_results.items()):
            data = r.get("data", {})
            if data.get("attack_applied"):
                anomalies.append(
                    f"Peer 0{pid} submitted a poisoned update ({data.get('attack_type', attack_type)}, "
                    f"||ΔW||={data.get('update_norm', 0.0):.2f})."
                )

    trust_summary: Optional[Dict[str, Any]] = None
    trust_scores_map: Dict[str, float] = {}
    agg_weights_map: Dict[str, float] = {}
    if trust_report is not None:
        dm = trust_report.get("detector_metrics", {})
        flagged = dm.get("flagged_peers", [])
        trust_scores_map = {str(k): v for k, v in (trust_report.get("trust_scores") or {}).items()}
        agg_weights_map = {str(k): v for k, v in (trust_report.get("aggregation_weights") or {}).items()}
        trust_summary = {
            "loo_executed": bool(trust_report.get("loo_executed")),
            "loo_reason": trust_report.get("loo_reason", "skipped"),
            "flagged_peers": flagged,
            "detection_rate": dm.get("detection_rate"),
            "precision": dm.get("precision"),
            "f1_score": dm.get("f1_score"),
            "fpr": dm.get("fpr"),
            "full_val_metrics": trust_report.get("full_val_metrics"),
            "peers": trust_report.get("peers", {}),
        }
        if flagged:
            anomalies.append(
                "Trust defense flagged peer(s): "
                + ", ".join(f"Peer 0{p}" for p in flagged)
                + f" (DR={_fmt_pct(dm.get('detection_rate'))}, F1={_fmt_pct(dm.get('f1_score'))})."
            )
        if trust_report.get("loo_executed"):
            anomalies.append(
                f"Leave-One-Out (LOO) contribution evaluation triggered ({trust_report.get('loo_reason')})."
            )

    if log_analysis["error_event_count"] > 0:
        anomalies.append(f"Detected {log_analysis['error_event_count']} error event(s) in round logs.")

    peer_rows: List[Dict[str, Any]] = []
    trust_peers = (trust_report or {}).get("peers", {})
    for pid in sorted(train_results.keys()):
        data = train_results[pid].get("data", {})
        hist = data.get("history", {})
        accs = hist.get("epoch_accuracy", [])
        losses = hist.get("epoch_loss", [])
        tinfo = trust_peers.get(str(pid), {})
        peer_rows.append(
            {
                "peer_id": pid,
                "is_leader": pid == leader_id,
                "local_accuracy": accs[-1] if accs else None,
                "local_loss": losses[-1] if losses else None,
                "update_norm": data.get("update_norm"),
                "attack_applied": bool(data.get("attack_applied", False)),
                "trust_score": tinfo.get("trust_score"),
                "aggregation_weight": tinfo.get("aggregation_weight"),
                "flagged": bool(tinfo.get("flagged", False)),
            }
        )

    elec_method = (leader_election or {}).get("method", "round_robin")
    eligible = (leader_election or {}).get("eligible_leaders", [])
    delta_str = (
        f"{acc_delta * 100:+.2f}%" if acc_delta is not None else "baseline"
    )
    summary_text = (
        f"Round {round_num}/{total_rounds} elected Peer 0{leader_id} ({elec_method}, "
        f"{len(eligible)} eligible) in {duration_seconds:.2f}s. "
        f"Global test accuracy: {_fmt_pct(global_test_accuracy)} ({delta_str}). "
        f"Log status: {log_analysis['health_status']} ({log_analysis['total_events']} events)."
    )

    md_lines = [
        f"# Swarm Learning Round {round_num}/{total_rounds} Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Strategy:** `{strategy}` | **Defense:** `{defense_mode}` | **Attack:** `{attack_type}`",
        f"- **Round Leader:** Peer 0{leader_id} (`{elec_method}`, eligible={eligible})",
        f"- **Duration:** {duration_seconds:.2f}s | **Verification:** {'PASSED' if verification_passed else 'FAILED'}",
        f"- **Global Test Accuracy:** {_fmt_pct(global_test_accuracy)} ({delta_str}) | **Avg Local Acc:** {_fmt_pct(avg_local_accuracy)}",
        f"- **Log Health:** `{log_analysis['health_status']}` ({log_analysis['total_events']} log events, "
        f"{log_analysis['attack_event_count']} security events, {log_analysis['error_event_count']} errors)",
        "",
        "## Per-Peer Summary",
        "| Peer | Role | Local Acc | Update Norm | Trust Score | Weight | Flagged |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for pr in peer_rows:
        role = "Leader" if pr["is_leader"] else ("Malicious" if pr["attack_applied"] else "Honest")
        norm_s = f"{pr['update_norm']:.2f}" if pr["update_norm"] is not None else "N/A"
        ts_s = f"{pr['trust_score']:.3f}" if pr["trust_score"] is not None else "N/A"
        wt_s = f"{pr['aggregation_weight'] * 100:.1f}%" if pr["aggregation_weight"] is not None else "N/A"
        md_lines.append(
            f"| Peer 0{pr['peer_id']} | {role} | {_fmt_pct(pr['local_accuracy'])} | {norm_s} | {ts_s} | {wt_s} | {'YES' if pr['flagged'] else 'No'} |"
        )

    if anomalies:
        md_lines.extend(["", "## Log Analyzer Findings & Anomalies"])
        for item in anomalies:
            md_lines.append(f"- {item}")

    return {
        "round": round_num,
        "total_rounds": total_rounds,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "leader_id": leader_id,
        "leader_election": leader_election,
        "strategy": strategy,
        "defense_mode": defense_mode,
        "attack_type": attack_type,
        "malicious_peer_id": malicious_peer_id if attack_type != "none" else None,
        "duration_seconds": round(duration_seconds, 3),
        "verification_passed": verification_passed,
        "metrics": {
            "global_test_accuracy": global_test_accuracy,
            "accuracy_delta": acc_delta,
            "avg_local_accuracy": avg_local_accuracy,
            "avg_loss": avg_loss,
        },
        "aggregated": {
            "global_test_accuracy": global_test_accuracy,
            "accuracy_delta": acc_delta,
            "aggregation_weights": agg_weights_map,
            "verification_passed": verification_passed,
        },
        "trust_scores": trust_scores_map,
        "peers": peer_rows,
        "trust_summary": trust_summary,
        "log_analysis": log_analysis,
        "anomalies": anomalies,
        "summary_text": summary_text,
    }


def generate_training_report(
    *,
    round_reports: List[Dict[str, Any]],
    final_evaluation: Optional[Dict[str, Any]],
    all_logs: List[Dict[str, Any]],
    strategy: str,
    defense_mode: str,
    attack_type: str,
    malicious_peer_id: Optional[int],
    total_rounds: int,
    leader_history: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Generate the comprehensive end-of-training report from all rounds & logs."""
    log_analysis = analyze_logs(all_logs)
    completed = len(round_reports)
    total_duration = sum(float(r.get("duration_seconds", 0.0)) for r in round_reports)
    avg_duration = (total_duration / completed) if completed > 0 else 0.0

    accs = [
        r["metrics"]["global_test_accuracy"]
        for r in round_reports
        if r.get("metrics", {}).get("global_test_accuracy") is not None
    ]
    first_acc = accs[0] if accs else None
    last_acc = accs[-1] if accs else None
    best_acc = max(accs) if accs else None
    best_round = (
        max(
            (r for r in round_reports if r.get("metrics", {}).get("global_test_accuracy") is not None),
            key=lambda r: r["metrics"]["global_test_accuracy"],
        )["round"]
        if accs
        else None
    )

    # Leader election audit
    leader_counts: Dict[str, int] = dict(
        Counter(f"Peer 0{h['leader_id']}" for h in leader_history if h.get("leader_id"))
    )
    malicious_leader_rounds = [
        h["round"]
        for h in leader_history
        if attack_type != "none" and malicious_peer_id is not None and h.get("leader_id") == malicious_peer_id
    ]

    # Per-peer longitudinal summary
    peer_stats: Dict[int, Dict[str, Any]] = {}
    for r in round_reports:
        for pr in r.get("peers", []):
            pid = pr["peer_id"]
            st = peer_stats.setdefault(
                pid,
                {
                    "peer_id": pid,
                    "rounds_participated": 0,
                    "times_leader": 0,
                    "times_flagged": 0,
                    "trust_scores": [],
                    "weights": [],
                    "update_norms": [],
                },
            )
            st["rounds_participated"] += 1
            if pr.get("is_leader"):
                st["times_leader"] += 1
            if pr.get("flagged"):
                st["times_flagged"] += 1
            if pr.get("trust_score") is not None:
                st["trust_scores"].append(float(pr["trust_score"]))
            if pr.get("aggregation_weight") is not None:
                st["weights"].append(float(pr["aggregation_weight"]))
            if pr.get("update_norm") is not None:
                st["update_norms"].append(float(pr["update_norm"]))

    peer_summary: List[Dict[str, Any]] = []
    for pid in sorted(peer_stats.keys()):
        st = peer_stats[pid]
        ts = st["trust_scores"]
        ws = st["weights"]
        ns = st["update_norms"]
        peer_summary.append(
            {
                "peer_id": pid,
                "rounds_participated": st["rounds_participated"],
                "times_leader": st["times_leader"],
                "times_flagged": st["times_flagged"],
                "avg_trust_score": (sum(ts) / len(ts)) if ts else None,
                "avg_aggregation_weight": (sum(ws) / len(ws)) if ws else None,
                "avg_update_norm": (sum(ns) / len(ns)) if ns else None,
            }
        )

    final_acc = (final_evaluation or {}).get("test_accuracy")
    final_f1 = (final_evaluation or {}).get("macro_f1")
    final_asr = (final_evaluation or {}).get("asr")

    summary_text = (
        f"Completed {completed}/{total_rounds} rounds ({strategy.upper()}, {defense_mode.upper()}, "
        f"attack={attack_type.upper()}) in {total_duration:.2f}s. "
        f"Final test accuracy: {_fmt_pct(final_acc if final_acc is not None else last_acc)}. "
        f"Log Analyzer status: {log_analysis['health_status']} "
        f"({log_analysis['total_events']} events, {log_analysis['attack_event_count']} security alerts, "
        f"{log_analysis['error_event_count']} errors)."
    )

    md_lines = [
        "# Decentralized Swarm Learning — Full Training Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Configuration:** Strategy=`{strategy}`, Defense=`{defense_mode}`, Attack=`{attack_type}`"
        + (f" (Malicious Peer 0{malicious_peer_id})" if attack_type != "none" and malicious_peer_id else ""),
        f"- **Rounds Completed:** {completed}/{total_rounds} | **Total Duration:** {total_duration:.2f}s (avg {avg_duration:.2f}s/round)",
        f"- **Final Global Test Accuracy:** {_fmt_pct(final_acc if final_acc is not None else last_acc)}"
        + (f" | **Macro F1:** {_fmt_pct(final_f1)}" if final_f1 is not None else "")
        + (f" | **ASR:** {_fmt_pct(final_asr)}" if final_asr is not None else ""),
        f"- **Best Round:** {f'Round {best_round} ({_fmt_pct(best_acc)})' if best_round else 'N/A'}",
        f"- **Log Health:** `{log_analysis['health_status']}` ({log_analysis['total_events']} events)",
        "",
        "## Round-by-Round Progression",
        "| Round | Leader | Global Acc | Δ Acc | Duration | LOO Run | Flagged | Status |",
        "|---:|---|---:|---:|---:|---|---|---|",
    ]
    for r in round_reports:
        m = r.get("metrics", {})
        ts = r.get("trust_summary") or {}
        flagged = ts.get("flagged_peers", [])
        delta = m.get("accuracy_delta")
        delta_s = f"{delta * 100:+.2f}%" if delta is not None else "—"
        loo_s = f"Yes ({ts.get('loo_reason')})" if ts.get("loo_executed") else "No"
        flg_s = ", ".join(f"P0{p}" for p in flagged) if flagged else "None"
        md_lines.append(
            f"| {r['round']} | Peer 0{r['leader_id']} | {_fmt_pct(m.get('global_test_accuracy'))} | {delta_s} | "
            f"{r['duration_seconds']:.2f}s | {loo_s} | {flg_s} | {r['log_analysis']['health_status']} |"
        )

    md_lines.extend(
        [
            "",
            "## Per-Peer Longitudinal Summary",
            "| Peer | Times Leader | Times Flagged | Avg Trust | Avg Weight | Avg ||ΔW|| |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ps in peer_summary:
        t_s = f"{ps['avg_trust_score']:.3f}" if ps["avg_trust_score"] is not None else "N/A"
        w_s = f"{ps['avg_aggregation_weight'] * 100:.1f}%" if ps["avg_aggregation_weight"] is not None else "N/A"
        n_s = f"{ps['avg_update_norm']:.2f}" if ps["avg_update_norm"] is not None else "N/A"
        md_lines.append(
            f"| Peer 0{ps['peer_id']} | {ps['times_leader']} | {ps['times_flagged']} | {t_s} | {w_s} | {n_s} |"
        )

    md_lines.extend(
        [
            "",
            "## Leader Election & Log Analyzer Audit",
            f"- **Leader Distribution:** {leader_counts or 'None'}",
            f"- **Compromised Leader Elections:** {malicious_leader_rounds if malicious_leader_rounds else 'None (0)'}",
            f"- **Log Event Breakdown:** {log_analysis['level_counts']}",
        ]
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "strategy": strategy,
            "defense_mode": defense_mode,
            "attack_type": attack_type,
            "malicious_peer_id": malicious_peer_id if attack_type != "none" else None,
            "total_rounds": total_rounds,
            "completed_rounds": completed,
        },
        "convergence": {
            "first_round_accuracy": first_acc,
            "final_round_accuracy": last_acc,
            "best_round": best_round,
            "best_accuracy": best_acc,
            "accuracy_gain": ((last_acc - first_acc) if (last_acc is not None and first_acc is not None) else None),
            "total_duration_seconds": round(total_duration, 3),
            "avg_round_duration_seconds": round(avg_duration, 3),
        },
        "final_evaluation": final_evaluation,
        "leader_audit": {
            "distribution": leader_counts,
            "malicious_leader_rounds": malicious_leader_rounds,
        },
        "peer_summary": peer_summary,
        "rounds": round_reports,
        "log_analysis": log_analysis,
        "summary_text": summary_text,
    }


def save_report_files(report_dir: Path, filename_stem: str, report: Dict[str, Any]) -> Dict[str, str]:
    """Persist JSON report to disk."""
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / f"{filename_stem}.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"json": str(json_path)}
