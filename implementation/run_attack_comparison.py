"""Run a real MNIST Scaling-Attack comparison (FedAvg vs Multi-Factor) and generate a PDF report with graphs."""

from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import Subset

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

_HERE = Path(__file__).resolve().parent
IMPL_DIR = _HERE if _HERE.name == "implementation" else _HERE / "implementation"
os.environ.setdefault("MNIST_ROOT", str(IMPL_DIR / "data" / "mnist"))
sys.path.insert(0, str(IMPL_DIR))

from aggregation.swarm import average_state_dicts
from aggregation.trust import TrustConfig, TrustTracker, select_trust_leader
from data.mnist import get_peer_dataset, get_test_dataset, make_dataloader
from models.cnn import BasicCNN, train_model
from orchestrator import evaluate_state_dict_detailed


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_experiment(
    *,
    defense_mode: str,
    rounds: int = 6,
    local_epochs: int = 2,
    batch_size: int = 64,
    strategy: str = "non_iid",
    malicious_peer_id: int = 6,
    scale: float = 10.0,
    seed: int = 42,
) -> Dict[str, Any]:
    set_seed(seed)
    device = torch.device("cpu")
    peer_ids = [1, 2, 3, 4, 5, 6]
    mnist_root = str(IMPL_DIR / "data" / "mnist")

    peer_datasets = {
        pid: get_peer_dataset(peer_id=pid, strategy=strategy)
        for pid in peer_ids
    }
    sample_counts = {pid: len(peer_datasets[pid]) for pid in peer_ids}
    test_ds = get_test_dataset(root=mnist_root)
    test_loader = make_dataloader(test_ds, batch_size=128, shuffle=False)
    val_loader = make_dataloader(Subset(test_ds, list(range(1000))), batch_size=128, shuffle=False)

    # Shared initial model W0
    init_model = BasicCNN().to(device)
    global_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    trust_tracker = TrustTracker(peer_ids=peer_ids, config=TrustConfig())
    rng = random.Random(seed)
    round_records: List[Dict[str, Any]] = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        if defense_mode == "fedavg":
            leader_id = peer_ids[(r - 1) % len(peer_ids)]
            eligible_leaders = list(peer_ids)
        else:
            leader_id, eligible_leaders, _ = select_trust_leader(
                peer_ids,
                trust_tracker.prev_trust,
                threshold=trust_tracker.config.threshold,
                top_k=3,
                rng=rng,
            )

        local_states: Dict[int, Dict[str, torch.Tensor]] = {}
        local_accs: List[float] = []
        for pid in peer_ids:
            m = BasicCNN().to(device)
            m.load_state_dict(copy.deepcopy(global_state))
            loader = make_dataloader(peer_datasets[pid], batch_size=batch_size, shuffle=True)
            hist = train_model(m, loader, epochs=local_epochs, device=device)
            if hist.get("epoch_accuracy"):
                local_accs.append(float(hist["epoch_accuracy"][-1]))

            if pid == malicious_peer_id:
                # Apply scaling attack: DeltaW_mal = scale * (W_local - W_t)
                trained = m.state_dict()
                poisoned = {
                    k: global_state[k] + scale * (trained[k] - global_state[k])
                    for k in global_state
                }
                local_states[pid] = {k: v.detach().clone() for k, v in poisoned.items()}
            else:
                local_states[pid] = {k: v.detach().clone() for k, v in m.state_dict().items()}

        if defense_mode == "fedavg":
            agg_state = average_state_dicts([local_states[pid] for pid in peer_ids])
            global_state = {k: torch.tensor(v, dtype=torch.float32) for k, v in agg_state.items()}
            trust_scores = {str(pid): 1.0 for pid in peer_ids}
            agg_weights = {str(pid): round(1.0 / len(peer_ids), 4) for pid in peer_ids}
            flagged = []
            dr = 0.0
            fpr = 0.0
            loo_executed = False
            loo_reason = "N/A (FedAvg)"
        else:
            rep = trust_tracker.evaluate_round(
                round_num=r,
                total_rounds=rounds,
                base_state=global_state,
                local_states=local_states,
                sample_counts=sample_counts,
                val_loader=val_loader,
                defense_mode="multi_factor",
                malicious_peer_ids=[malicious_peer_id],
                device=device,
            )
            global_state = {
                k: torch.tensor(v, dtype=torch.float32)
                for k, v in rep["aggregated_state_dict"].items()
            }
            trust_scores = {str(pid): round(float(rep["trust_scores"][pid]), 4) for pid in peer_ids}
            agg_weights = {str(pid): round(float(rep["aggregation_weights"][pid]), 4) for pid in peer_ids}
            dm = rep["detector_metrics"]
            flagged = dm["flagged_peers"]
            dr = float(dm["detection_rate"]) if dm["detection_rate"] is not None else 0.0
            fpr = float(dm["fpr"])
            loo_executed = bool(rep["loo_executed"])
            loo_reason = rep["loo_reason"]

        eval_det = evaluate_state_dict_detailed(global_state, test_loader, attack_type="scaling")
        round_records.append(
            {
                "round": r,
                "leader_id": leader_id,
                "eligible_leaders": eligible_leaders,
                "global_accuracy": float(eval_det["accuracy"]),
                "macro_f1": float(eval_det["macro_f1"]),
                "asr": float(eval_det["asr"]),
                "avg_local_accuracy": float(sum(local_accs) / len(local_accs)),
                "trust_scores": trust_scores,
                "aggregation_weights": agg_weights,
                "flagged_peers": flagged,
                "detection_rate": dr,
                "fpr": fpr,
                "loo_executed": loo_executed,
                "loo_reason": loo_reason,
                "duration_seconds": round(time.time() - t0, 2),
            }
        )
        print(
            f"[{defense_mode.upper()}] Round {r}/{rounds} | Leader=P0{leader_id} | "
            f"Acc={eval_det['accuracy']*100:.2f}% | Flagged={flagged} | P6_Trust={trust_scores['6']}"
        )

    final_eval = evaluate_state_dict_detailed(global_state, test_loader, attack_type="scaling")
    return {
        "defense_mode": defense_mode,
        "rounds": round_records,
        "final_evaluation": {
            "test_accuracy": float(final_eval["accuracy"]),
            "macro_precision": float(final_eval["macro_precision"]),
            "macro_recall": float(final_eval["macro_recall"]),
            "macro_f1": float(final_eval["macro_f1"]),
            "asr": float(final_eval["asr"]),
        },
    }


def make_charts(fed: Dict[str, Any], mf: Dict[str, Any], out_dir: Path, ts: str) -> Dict[str, Path]:
    plt.rcParams.update({"figure.dpi": 160, "axes.grid": True, "grid.alpha": 0.3})
    rounds = [r["round"] for r in mf["rounds"]]

    # 1. Global Test Accuracy per Round
    p1 = out_dir / f"chart_acc_{ts}.png"
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(rounds, [r["global_accuracy"] * 100 for r in fed["rounds"]], marker="o", linewidth=2.2, color="#dc2626", label="FedAvg Baseline (No Defense)")
    ax.plot(rounds, [r["global_accuracy"] * 100 for r in mf["rounds"]], marker="s", linewidth=2.2, color="#059669", label="Multi-Factor Defense (Tuned)")
    ax.set_title("Global Test Accuracy Under Scaling Attack (c=10, Peer 6)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(rounds)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)

    # 2. Round-wise Trust Scores (Multi-Factor)
    p2 = out_dir / f"chart_trust_{ts}.png"
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    palette = ["#2563eb", "#0891b2", "#059669", "#7c3aed", "#d97706", "#dc2626"]
    for pid in range(1, 7):
        ys = [r["trust_scores"][str(pid)] for r in mf["rounds"]]
        lbl = f"Peer {pid} (Malicious)" if pid == 6 else f"Peer {pid} (Honest)"
        lw = 2.6 if pid == 6 else 1.6
        ls = "--" if pid == 6 else "-"
        ax.plot(rounds, ys, marker="o", linewidth=lw, linestyle=ls, color=palette[pid - 1], label=lbl)
    ax.axhline(0.50, color="#1e293b", linestyle=":", linewidth=1.6, label="Detection Threshold (τ = 0.50)")
    ax.set_title("Round-Wise Peer Trust Scores (Multi-Factor Defense)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Trust Score")
    ax.set_xticks(rounds)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="center right", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)

    # 3. Final Performance Comparison Bar Chart
    p3 = out_dir / f"chart_final_{ts}.png"
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    metrics = ["Final Accuracy (%)", "Macro F1 (%)", "Attack Success Rate (%)"]
    fed_vals = [
        fed["final_evaluation"]["test_accuracy"] * 100,
        fed["final_evaluation"]["macro_f1"] * 100,
        fed["final_evaluation"]["asr"] * 100,
    ]
    mf_vals = [
        mf["final_evaluation"]["test_accuracy"] * 100,
        mf["final_evaluation"]["macro_f1"] * 100,
        mf["final_evaluation"]["asr"] * 100,
    ]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, fed_vals, w, color="#dc2626", label="FedAvg Baseline")
    b2 = ax.bar(x + w / 2, mf_vals, w, color="#059669", label="Multi-Factor Defense")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_title("Final Model Performance Comparison (Scaling Attack)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 112)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)

    # 4. Average Aggregation Weight per Peer
    p4 = out_dir / f"chart_weights_{ts}.png"
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    pids = [1, 2, 3, 4, 5, 6]
    fed_w = [np.mean([r["aggregation_weights"][str(p)] * 100 for r in fed["rounds"]]) for p in pids]
    mf_w = [np.mean([r["aggregation_weights"][str(p)] * 100 for r in mf["rounds"]]) for p in pids]
    x = np.arange(len(pids))
    b1 = ax.bar(x - w / 2, fed_w, w, color="#94a3b8", label="FedAvg (Equal 16.7%)")
    b2 = ax.bar(x + w / 2, mf_w, w, color="#2563eb", label="Multi-Factor (Quarantines P6)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_title("Average Aggregation Weight per Peer Across Rounds", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Peer {p}" + (" (Mal)" if p == 6 else "") for p in pids])
    ax.set_ylabel("Aggregation Weight (%)")
    ax.set_ylim(0, 28)
    ax.legend()
    fig.tight_layout()
    fig.savefig(p4)
    plt.close(fig)

    return {"acc": p1, "trust": p2, "final": p3, "weights": p4}


def build_pdf(
    *,
    pdf_path: Path,
    fed: Dict[str, Any],
    mf: Dict[str, Any],
    charts: Dict[str, Path],
    config_info: Dict[str, Any],
) -> None:
    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=0.55 * inch, rightMargin=0.55 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=17, textColor=colors.HexColor("#0f172a"), spaceAfter=6)
    h2_style = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#1e3a8a"), spaceBefore=10, spaceAfter=5)
    body_style = ParagraphStyle("BodyCustom", parent=styles["Normal"], fontSize=9.5, leading=13.5, textColor=colors.HexColor("#1e293b"))

    story: List[Any] = []
    story.append(Paragraph("Decentralized Swarm Learning: Scaling Attack Comparison Report", title_style))
    story.append(Paragraph(
        f"<b>Generated:</b> {time.strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; "
        f"<b>Dataset:</b> MNIST (Non-IID, 6 Peers) &nbsp;|&nbsp; "
        f"<b>Attack:</b> Scaling (c=10.0 on Peer 6) &nbsp;|&nbsp; "
        f"<b>Rounds:</b> {config_info['rounds']} &nbsp;|&nbsp; <b>Local Epochs:</b> {config_info['local_epochs']}",
        body_style,
    ))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        f"<b>Tuned TrustConfig:</b> ws={config_info['trust_config']['ws']}, wm={config_info['trust_config']['wm']}, "
        f"wv={config_info['trust_config']['wv']}, wh={config_info['trust_config']['wh']}, "
        f"beta={config_info['trust_config']['beta']}, lam={config_info['trust_config']['lam']}, "
        f"threshold={config_info['trust_config']['threshold']}, loo_interval={config_info['trust_config']['loo_interval']}",
        body_style,
    ))
    story.append(Spacer(1, 10))

    # Executive Comparison Table
    story.append(Paragraph("1. FedAvg Baseline vs. Multi-Factor Defense Summary", h2_style))
    fe, me = fed["final_evaluation"], mf["final_evaluation"]
    avg_dr = np.mean([r["detection_rate"] for r in mf["rounds"]]) * 100
    avg_fpr = np.mean([r["fpr"] for r in mf["rounds"]]) * 100
    avg_p6_w_mf = np.mean([r["aggregation_weights"]["6"] for r in mf["rounds"]]) * 100
    avg_p6_w_fed = np.mean([r["aggregation_weights"]["6"] for r in fed["rounds"]]) * 100

    summary_rows = [
        ["Metric", "FedAvg Baseline (No Defense)", "Multi-Factor Defense (Tuned)", "Difference"],
        ["Final Global Test Accuracy", f"{fe['test_accuracy']*100:.2f}%", f"{me['test_accuracy']*100:.2f}%", f"{(me['test_accuracy']-fe['test_accuracy'])*100:+.2f} pp"],
        ["Macro F1-Score", f"{fe['macro_f1']*100:.2f}%", f"{me['macro_f1']*100:.2f}%", f"{(me['macro_f1']-fe['macro_f1'])*100:+.2f} pp"],
        ["Attack Success Rate (ASR)", f"{fe['asr']*100:.2f}%", f"{me['asr']*100:.2f}%", f"{(me['asr']-fe['asr'])*100:+.2f} pp"],
        ["Malicious Peer Detection Rate", "0.00% (None)", f"{avg_dr:.1f}%", f"+{avg_dr:.1f} pp"],
        ["False Positive Rate (FPR)", "0.00% (N/A)", f"{avg_fpr:.1f}%", f"{avg_fpr:.1f}%"],
        ["Malicious Peer 6 Avg Weight", f"{avg_p6_w_fed:.2f}%", f"{avg_p6_w_mf:.2f}%", f"{avg_p6_w_mf - avg_p6_w_fed:+.2f} pp"],
    ]
    t1 = Table(summary_rows, colWidths=[2.2 * inch, 1.7 * inch, 1.7 * inch, 1.2 * inch])
    t1.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(t1)
    story.append(Spacer(1, 10))

    # Charts 1 & 2
    story.append(Paragraph("2. Accuracy Convergence & Round-Wise Trust Scores", h2_style))
    story.append(Image(str(charts["acc"]), width=6.8 * inch, height=3.3 * inch))
    story.append(Spacer(1, 6))
    story.append(Image(str(charts["trust"]), width=6.8 * inch, height=3.4 * inch))
    story.append(PageBreak())

    # Charts 3 & 4
    story.append(Paragraph("3. Final Performance & Peer Aggregation Weight Comparison", h2_style))
    story.append(Image(str(charts["final"]), width=6.8 * inch, height=3.2 * inch))
    story.append(Spacer(1, 6))
    story.append(Image(str(charts["weights"]), width=6.8 * inch, height=3.2 * inch))
    story.append(Spacer(1, 10))

    # Round-wise Trust Score Table
    story.append(Paragraph("4. Round-Wise Trust Scores & Detection Audit (Multi-Factor)", h2_style))
    trust_rows = [["Round", "Leader", "P1", "P2", "P3", "P4", "P5", "P6 (Mal)", "Flagged", "MF Acc", "FedAvg Acc"]]
    for rf, rm in zip(fed["rounds"], mf["rounds"]):
        ts = rm["trust_scores"]
        flg = ",".join(f"P{p}" for p in rm["flagged_peers"]) or "None"
        trust_rows.append([
            str(rm["round"]),
            f"P{rm['leader_id']}",
            f"{ts['1']:.3f}",
            f"{ts['2']:.3f}",
            f"{ts['3']:.3f}",
            f"{ts['4']:.3f}",
            f"{ts['5']:.3f}",
            f"{ts['6']:.3f}",
            flg,
            f"{rm['global_accuracy']*100:.2f}%",
            f"{rf['global_accuracy']*100:.2f}%",
        ])
    t2 = Table(trust_rows, colWidths=[0.48*inch, 0.52*inch, 0.54*inch, 0.54*inch, 0.54*inch, 0.54*inch, 0.54*inch, 0.65*inch, 0.65*inch, 0.68*inch, 0.72*inch])
    t2.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 7.8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
        ("TEXTCOLOR", (7, 1), (7, -1), colors.HexColor("#dc2626")),
        ("FONTNAME", (7, 1), (7, -1), "Helvetica-Bold"),
        ("PADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t2)

    doc.build(story)


def main() -> None:
    records_dir = IMPL_DIR / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")

    rounds = 20
    local_epochs = 1
    print("=== Running FedAvg Baseline under Scaling Attack (c=10.0, Peer 6) ===")
    fed_res = run_experiment(defense_mode="fedavg", rounds=rounds, local_epochs=local_epochs)
    print("\n=== Running Multi-Factor Defense under Scaling Attack (c=10.0, Peer 6) ===")
    mf_res = run_experiment(defense_mode="multi_factor", rounds=rounds, local_epochs=local_epochs)

    cfg = TrustConfig()
    config_info = {
        "rounds": rounds,
        "local_epochs": local_epochs,
        "batch_size": 64,
        "strategy": "non_iid",
        "attack_type": "scaling",
        "scale": 10.0,
        "malicious_peer_id": 6,
        "trust_config": {
            "ws": cfg.ws, "wm": cfg.wm, "wv": cfg.wv, "wh": cfg.wh,
            "beta": cfg.beta, "lam": cfg.lam, "threshold": cfg.threshold, "loo_interval": cfg.loo_interval,
        },
    }

    charts = make_charts(fed_res, mf_res, records_dir, ts)
    pdf_path = records_dir / f"attack_comparison_report_{ts}.pdf"
    build_pdf(pdf_path=pdf_path, fed=fed_res, mf=mf_res, charts=charts, config_info=config_info)

    json_path = records_dir / f"attack_comparison_{ts}.json"
    json_path.write_text(json.dumps({"config": config_info, "fedavg": fed_res, "multi_factor": mf_res}, indent=2), encoding="utf-8")

    # Remove intermediate chart PNGs after embedding in PDF so records/ stays clean
    for cp in charts.values():
        cp.unlink(missing_ok=True)

    print(f"\nPDF_REPORT: {pdf_path}")
    print(f"JSON_DATA: {json_path}")


if __name__ == "__main__":
    main()
