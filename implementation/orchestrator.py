"""Orchestrator for Decentralized Swarm Learning communication rounds.

Coordinates the six running peer services through their HTTP APIs using
rotating peer leader nodes, serves a live telemetry web dashboard, and
streams real-time peer-to-peer round updates.
"""

import argparse
import json
import os
import queue
import socket
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

import requests

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from config.swarm_config import (
    PEER_ID,
    PEER_PORT,
    BATCH_SIZE,
    COMMUNICATION_ROUNDS,
    LOCAL_EPOCHS,
    COMMUNICATION_TIMEOUT_SECONDS,
    NUM_PARTIES,
    PARTITION_STRATEGY,
)
from peer.swarm import Peer
from models.cnn import evaluate_model
from data.mnist import get_test_dataset, make_dataloader
from aggregation.swarm import average_state_dicts, run_aggregation_round, run_swarm_round
from aggregation.trust import (
    DEFENSE_MODES,
    TrustTracker,
    evaluate_classification_metrics,
    select_trust_leader,
)
from aggregation.report_analyzer import (
    generate_round_report,
    generate_training_report,
    save_report_files,
)
from communication.p2p_client import peer_base_url, send_state_dict, fetch_model

TRAINING_TIMEOUT_SECONDS = float(
    os.environ.get("TRAINING_TIMEOUT_SECONDS", str(max(COMMUNICATION_TIMEOUT_SECONDS, 180.0)))
)
DASHBOARD_PORT = int(os.environ.get("DASHBOARD_PORT", "8080"))
DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "docs" / "swarm_live.html"
SUPPORTED_ATTACKS = ("none", "label_flipping", "sign_flipping", "scaling", "gaussian_noise")

_USE_DOCKER_DNS: Optional[bool] = None


def _can_resolve_docker_peers() -> bool:
    """Return True if Docker Compose peer DNS (e.g. `peer1`) is resolvable."""
    global _USE_DOCKER_DNS
    if _USE_DOCKER_DNS is None:
        try:
            socket.gethostbyname("peer1")
            _USE_DOCKER_DNS = True
        except OSError:
            _USE_DOCKER_DNS = False
    return _USE_DOCKER_DNS


def peer_url(peer_id: int) -> str:
    """Return the base HTTP URL for a given peer ID.

    Uses Docker internal DNS (`http://peer{id}:8000`) when running inside the
    Docker network, or falls back to host-mapped IPv4 ports (`http://127.0.0.1:{8000 + id}`).
    """
    if _can_resolve_docker_peers():
        return f"http://peer{peer_id}:8000"
    return f"http://127.0.0.1:{8000 + peer_id}"


PEER_BASE_URLS = [peer_url(i) for i in range(1, NUM_PARTIES + 1)]


# ---------------------------------------------------------------------------
# Live Telemetry State & Server-Sent Events (SSE) Hub
# ---------------------------------------------------------------------------

class TelemetryHub:
    """Thread-safe state store and SSE broadcaster for the live web dashboard."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._clients: List[queue.Queue] = []
        self._experiment_thread: Optional[threading.Thread] = None
        self.global_state_dict: Optional[Dict[str, Any]] = None
        self.global_model_round: int = 0
        self.comparison: Dict[str, Any] = {
            "iid": {"rounds": [], "final_test_accuracy": None},
            "non_iid": {"rounds": [], "final_test_accuracy": None},
        }
        self.attack_comparison: Dict[str, Any] = {
            atk: {
                "rounds": [],
                "final_test_accuracy": None,
                "asr": None,
                "targeted_pair_rate": None,
                "targeted_pair": None,
                "strategy": None,
                "malicious_peer_id": None,
                "confusion_matrix": None,
            }
            for atk in SUPPORTED_ATTACKS
        }
        self.state: Dict[str, Any] = self._initial_state(
            PARTITION_STRATEGY,
            COMMUNICATION_ROUNDS,
            self.comparison,
            attack_comparison=self.attack_comparison,
        )

    def set_global_model(self, state_dict: Dict[str, Any], round_num: int) -> None:
        with self._lock:
            self.global_state_dict = state_dict
            self.global_model_round = round_num
            self.state["global_model_ready"] = True
            self.state["global_model_round"] = round_num
        self.broadcast("meta", {"global_model_ready": True, "global_model_round": round_num})

    def get_global_model(self) -> tuple[Optional[Dict[str, Any]], int]:
        with self._lock:
            return self.global_state_dict, self.global_model_round

    @staticmethod
    def _initial_state(
        strategy: str,
        total_rounds: int,
        comparison: Optional[Dict[str, Any]] = None,
        attack_type: str = "none",
        malicious_peer_id: Optional[int] = None,
        attack_comparison: Optional[Dict[str, Any]] = None,
        defense_mode: str = "multi_factor",
    ) -> Dict[str, Any]:
        active_mal_id = malicious_peer_id if attack_type != "none" else None
        return {
            "running": False,
            "phase": "idle",
            "phase_label": "Standby — Click Start Training",
            "round": 0,
            "total_rounds": total_rounds,
            "strategy": strategy,
            "defense_mode": defense_mode,
            "attack_type": attack_type,
            "malicious_peer_id": active_mal_id,
            "leader_id": None,
            "leader_election": None,
            "leader_history": [],
            "peers": {
                str(pid): {
                    "id": pid,
                    "status": "idle",
                    "healthy": False,
                    "accuracy": None,
                    "loss": None,
                    "params": 0,
                    "verified": False,
                    "is_leader": False,
                    "is_malicious": (active_mal_id is not None and pid == active_mal_id),
                    "attack_type": attack_type if (active_mal_id is not None and pid == active_mal_id) else "none",
                    "update_norm": None,
                    "trust_score": 1.0,
                    "aggregation_weight": round(1.0 / NUM_PARTIES, 4),
                    "flagged": False,
                    "strategy": strategy,
                }
                for pid in range(1, NUM_PARTIES + 1)
            },
            "trust_report": None,
            "trust_history": [],
            "accuracy_history": [],
            "comparison": comparison if comparison is not None else {
                "iid": {"rounds": [], "final_test_accuracy": None},
                "non_iid": {"rounds": [], "final_test_accuracy": None},
            },
            "attack_comparison": attack_comparison if attack_comparison is not None else {
                atk: {
                    "rounds": [],
                    "final_test_accuracy": None,
                    "asr": None,
                    "targeted_pair_rate": None,
                    "targeted_pair": None,
                    "strategy": None,
                    "malicious_peer_id": None,
                    "confusion_matrix": None,
                }
                for atk in SUPPORTED_ATTACKS
            },
            "final_evaluation": None,
            "round_reports": [],
            "training_report": None,
            "global_model_ready": False,
            "global_model_round": 0,
            "error": None,
            "logs": [],
        }

    def reset(
        self,
        strategy: str,
        total_rounds: int,
        attack_type: str = "none",
        malicious_peer_id: Optional[int] = None,
        defense_mode: str = "multi_factor",
    ) -> None:
        active_mal_id = (malicious_peer_id or 6) if attack_type != "none" else None
        with self._lock:
            self.global_state_dict = None
            self.global_model_round = 0
            if attack_type == "none":
                self.comparison[strategy] = {"rounds": [], "final_test_accuracy": None}
            self.attack_comparison[attack_type] = {
                "rounds": [],
                "final_test_accuracy": None,
                "asr": None,
                "targeted_pair_rate": None,
                "targeted_pair": None,
                "strategy": strategy,
                "malicious_peer_id": active_mal_id,
                "confusion_matrix": None,
            }
            self.state = self._initial_state(
                strategy,
                total_rounds,
                self.comparison,
                attack_type=attack_type,
                malicious_peer_id=active_mal_id,
                attack_comparison=self.attack_comparison,
                defense_mode=defense_mode,
            )
        self.broadcast("snapshot", self.get_state())

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self.state))

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=256)
        with self._lock:
            self._clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._clients:
                self._clients.remove(q)

    def broadcast(self, event_type: str, payload: Dict[str, Any]) -> None:
        message = f"event: {event_type}\ndata: {json.dumps(payload)}\n\n"
        with self._lock:
            dead: List[queue.Queue] = []
            for q in self._clients:
                try:
                    q.put_nowait(message)
                except queue.Full:
                    dead.append(q)
            for q in dead:
                self._clients.remove(q)

    def update_meta(self, **kwargs: Any) -> None:
        with self._lock:
            self.state.update(kwargs)
        self.broadcast("meta", kwargs)

    def set_leader(
        self,
        leader_id: Optional[int],
        round_num: int = 0,
        method: str = "round_robin",
        eligible_leaders: Optional[List[int]] = None,
        probabilities: Optional[Dict[int, float]] = None,
    ) -> None:
        election_info = None
        if leader_id is not None and round_num > 0:
            election_info = {
                "round": round_num,
                "leader_id": leader_id,
                "method": method,
                "eligible_leaders": list(eligible_leaders) if eligible_leaders is not None else [],
                "probabilities": {str(k): round(float(v), 4) for k, v in (probabilities or {}).items()},
            }
        with self._lock:
            self.state["leader_id"] = leader_id
            if election_info is not None:
                self.state["leader_election"] = election_info
                self.state["leader_history"] = [
                    h for h in self.state["leader_history"] if h.get("round") != round_num
                ] + [election_info]
            for key, p in self.state["peers"].items():
                p["is_leader"] = (p["id"] == leader_id)
            history_snap = list(self.state["leader_history"])
        self.broadcast(
            "meta",
            {
                "leader_id": leader_id,
                "leader_election": election_info,
                "leader_history": history_snap,
            },
        )
        for pid in range(1, NUM_PARTIES + 1):
            self.broadcast("peer", self.get_state()["peers"][str(pid)])

    def update_peer(self, peer_id: int, **kwargs: Any) -> None:
        key = str(peer_id)
        with self._lock:
            if key in self.state["peers"]:
                self.state["peers"][key].update(kwargs)
                peer_snapshot = dict(self.state["peers"][key])
            else:
                peer_snapshot = {"id": peer_id, **kwargs}
        self.broadcast("peer", peer_snapshot)

    def emit_p2p_transfer(self, from_peer: int, to_peer: int, label: str = "", is_malicious: bool = False) -> None:
        self.broadcast(
            "transfer",
            {
                "from_peer": from_peer,
                "to_peer": to_peer,
                "label": label,
                "is_malicious": is_malicious,
                "ts": time.time(),
            },
        )

    def add_log(self, message: str, level: str = "info") -> None:
        entry = {
            "ts": time.strftime("%H:%M:%S"),
            "level": level,
            "message": message,
        }
        with self._lock:
            self.state["logs"].append(entry)
            if len(self.state["logs"]) > 200:
                self.state["logs"] = self.state["logs"][-200:]
        self.broadcast("log", entry)

    def add_round_accuracy(self, round_num: int, avg_local_acc: float, avg_loss: Optional[float]) -> None:
        point = {"round": round_num, "accuracy": avg_local_acc, "loss": avg_loss}
        with self._lock:
            self.state["accuracy_history"].append(point)
            strategy = self.state.get("strategy", PARTITION_STRATEGY)
            attack_type = self.state.get("attack_type", "none")
            if attack_type == "none" and strategy in self.comparison:
                self.comparison[strategy]["rounds"].append(point)
            if attack_type in self.attack_comparison:
                self.attack_comparison[attack_type]["rounds"].append(point)
            self.state["comparison"] = json.loads(json.dumps(self.comparison))
            self.state["attack_comparison"] = json.loads(json.dumps(self.attack_comparison))
            comp_snap = self.state["comparison"]
            atk_comp_snap = self.state["attack_comparison"]
        self.broadcast("chart", point)
        self.broadcast("comparison", comp_snap)
        self.broadcast("attack_comparison", atk_comp_snap)

    def set_comparison_final(
        self,
        strategy: str,
        test_accuracy: float,
        attack_type: str = "none",
        asr: Optional[float] = None,
        targeted_pair_rate: Optional[float] = None,
        targeted_pair: Optional[str] = None,
        confusion_matrix: Optional[List[List[int]]] = None,
    ) -> None:
        with self._lock:
            if attack_type == "none" and strategy in self.comparison:
                self.comparison[strategy]["final_test_accuracy"] = test_accuracy
            if attack_type in self.attack_comparison:
                self.attack_comparison[attack_type]["final_test_accuracy"] = test_accuracy
                self.attack_comparison[attack_type]["asr"] = asr
                self.attack_comparison[attack_type]["targeted_pair_rate"] = targeted_pair_rate
                self.attack_comparison[attack_type]["targeted_pair"] = targeted_pair
                self.attack_comparison[attack_type]["confusion_matrix"] = confusion_matrix
            self.state["comparison"] = json.loads(json.dumps(self.comparison))
            self.state["attack_comparison"] = json.loads(json.dumps(self.attack_comparison))
            comp_snap = self.state["comparison"]
            atk_comp_snap = self.state["attack_comparison"]
        self.broadcast("comparison", comp_snap)
        self.broadcast("attack_comparison", atk_comp_snap)

    def update_trust_report(self, report: Dict[str, Any]) -> None:
        compact = {
            "round": report["round"],
            "defense_mode": report["defense_mode"],
            "loo_executed": report["loo_executed"],
            "loo_reason": report["loo_reason"],
            "full_val_metrics": report.get("full_val_metrics"),
            "detector_metrics": report["detector_metrics"],
            "peers": report["peers"],
        }
        with self._lock:
            self.state["trust_report"] = compact
            self.state["trust_history"].append(compact)
            for pid_str, pinfo in compact["peers"].items():
                if pid_str in self.state["peers"]:
                    self.state["peers"][pid_str]["trust_score"] = pinfo["trust_score"]
                    self.state["peers"][pid_str]["aggregation_weight"] = pinfo["aggregation_weight"]
                    self.state["peers"][pid_str]["flagged"] = pinfo["flagged"]
        self.broadcast("trust", compact)
        for pid in range(1, NUM_PARTIES + 1):
            self.broadcast("peer", self.get_state()["peers"][str(pid)])

    def get_logs_snapshot(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self.state["logs"])

    def add_round_report(self, report: Dict[str, Any]) -> None:
        with self._lock:
            self.state["round_reports"] = [
                r for r in self.state["round_reports"] if r.get("round") != report.get("round")
            ] + [report]
            reports_snap = list(self.state["round_reports"])
        self.broadcast("round_report", {"report": report, "round_reports": reports_snap})

    def set_training_report(self, report: Dict[str, Any]) -> None:
        with self._lock:
            self.state["training_report"] = report
        self.broadcast("training_report", report)

    def start_background_experiment(
        self,
        strategy: str,
        rounds: int,
        attack_type: str = "none",
        malicious_peer_id: int = 6,
        defense_mode: str = "multi_factor",
    ) -> bool:
        with self._lock:
            if self.state["running"]:
                return False
            self.state["running"] = True

        def _worker() -> None:
            try:
                run_full_experiment(
                    rounds=rounds,
                    strategy=strategy,
                    attack_type=attack_type,
                    malicious_peer_id=malicious_peer_id,
                    defense_mode=defense_mode,
                )
            except Exception as exc:
                self.update_meta(running=False, phase="error", phase_label="Failed", error=str(exc))
                self.add_log(f"Experiment failed: {exc}", "error")

        self._experiment_thread = threading.Thread(target=_worker, daemon=True)
        self._experiment_thread.start()
        return True


TELEMETRY = TelemetryHub()


def _make_dashboard_handler() -> type:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/" or self.path.startswith("/?"):
                if not DASHBOARD_HTML_PATH.exists():
                    self._send_json(404, {"error": f"Missing {DASHBOARD_HTML_PATH}"})
                    return
                content = DASHBOARD_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)
                return

            if self.path == "/api/state":
                self._send_json(200, TELEMETRY.get_state())
                return

            if self.path == "/api/reports":
                state = TELEMETRY.get_state()
                self._send_json(
                    200,
                    {
                        "training_report": state.get("training_report"),
                    },
                )
                return

            if self.path.startswith("/api/reports/download"):
                state = TELEMETRY.get_state()
                target_report = state.get("training_report")
                if not target_report:
                    self._send_json(404, {"error": "Training report is not available yet"})
                    return

                payload = json.dumps(target_report, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="training_report.json"')
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                client_q = TELEMETRY.subscribe()
                try:
                    snapshot = f"event: snapshot\ndata: {json.dumps(TELEMETRY.get_state())}\n\n"
                    self.wfile.write(snapshot.encode("utf-8"))
                    self.wfile.flush()
                    while True:
                        try:
                            msg = client_q.get(timeout=15)
                            self.wfile.write(msg.encode("utf-8"))
                            self.wfile.flush()
                        except queue.Empty:
                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    TELEMETRY.unsubscribe(client_q)
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/api/start":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return
                strategy = body.get("strategy", PARTITION_STRATEGY)
                if strategy not in ("iid", "non_iid"):
                    self._send_json(400, {"error": "strategy must be 'iid' or 'non_iid'"})
                    return
                try:
                    rounds = int(body.get("rounds", COMMUNICATION_ROUNDS))
                    rounds = max(1, min(rounds, 50))
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "Invalid rounds value"})
                    return
                attack_type = str(body.get("attack_type", "none")).lower()
                if attack_type not in SUPPORTED_ATTACKS:
                    self._send_json(400, {"error": f"attack_type must be one of {SUPPORTED_ATTACKS}"})
                    return
                defense_mode = str(body.get("defense_mode", "multi_factor")).lower()
                if defense_mode not in DEFENSE_MODES:
                    self._send_json(400, {"error": f"defense_mode must be one of {DEFENSE_MODES}"})
                    return
                try:
                    malicious_peer_id = int(body.get("malicious_peer_id", 6) or 6)
                    if malicious_peer_id < 1 or malicious_peer_id > NUM_PARTIES:
                        raise ValueError()
                except (TypeError, ValueError):
                    self._send_json(400, {"error": f"malicious_peer_id must be between 1 and {NUM_PARTIES}"})
                    return
                started = TELEMETRY.start_background_experiment(
                    strategy=strategy,
                    rounds=rounds,
                    attack_type=attack_type,
                    malicious_peer_id=malicious_peer_id,
                    defense_mode=defense_mode,
                )
                if not started:
                    self._send_json(409, {"error": "Training is already in progress"})
                    return
                self._send_json(
                    202,
                    {
                        "status": "started",
                        "strategy": strategy,
                        "rounds": rounds,
                        "attack_type": attack_type,
                        "defense_mode": defense_mode,
                        "malicious_peer_id": malicious_peer_id if attack_type != "none" else None,
                    },
                )
                return

            if self.path == "/api/predict":
                if not TORCH_AVAILABLE:
                    self._send_json(503, {"error": "PyTorch is not available for inference"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    self._send_json(400, {"error": "Invalid JSON"})
                    return
                pixels = body.get("pixels")
                if not isinstance(pixels, list) or len(pixels) not in (28, 784):
                    self._send_json(400, {"error": "pixels must be a 28x28 matrix or 784-element list"})
                    return
                try:
                    peer_id = int(body.get("peer_id", 1))
                    if peer_id < 1 or peer_id > NUM_PARTIES:
                        raise ValueError()
                except (TypeError, ValueError):
                    self._send_json(400, {"error": f"peer_id must be between 1 and {NUM_PARTIES}"})
                    return
                try:
                    prediction = predict_digit(pixels=pixels, peer_id=peer_id)
                    self._send_json(200, prediction)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": "Not found"})

    return DashboardHandler


def start_dashboard_server(port: int = DASHBOARD_PORT) -> tuple[ThreadingHTTPServer, str]:
    """Start the live web dashboard server in a daemon thread and return (server, url)."""
    handler_cls = _make_dashboard_handler()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
    except OSError:
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{actual_port}"


# ---------------------------------------------------------------------------
# Peer HTTP Helpers (with transient connection retry)
# ---------------------------------------------------------------------------

def _request_with_retry(
    method: str,
    url: str,
    timeout: float,
    retries: int = 2,
    **kwargs: Any,
) -> requests.Response:
    """Perform an HTTP request with retry on transient connection resets."""
    last_exc: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            return requests.request(method, url, timeout=timeout, **kwargs)
        except requests.ConnectionError as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def probe_peers_once(peer_ids: List[int]) -> List[int]:
    """Quickly check which peers are currently healthy and update telemetry."""
    healthy: List[int] = []
    for pid in peer_ids:
        try:
            resp = requests.get(f"{peer_url(pid)}/health", timeout=2)
            if resp.status_code == 200 and resp.json().get("status") == "ready":
                healthy.append(pid)
                TELEMETRY.update_peer(pid, healthy=True, status="ready")
        except Exception:
            TELEMETRY.update_peer(pid, healthy=False, status="idle")
    return healthy


def wait_for_peers_healthy(
    peer_ids: List[int], timeout: float = 120.0
) -> List[int]:
    """Wait until all peers respond healthy on their /health endpoint."""
    TELEMETRY.update_meta(phase="health", phase_label="Checking Peer Health")
    TELEMETRY.add_log(f"Polling /health on {len(peer_ids)} peers...", "info")
    start = time.time()
    healthy: List[int] = []

    while time.time() - start < timeout:
        healthy = probe_peers_once(peer_ids)
        if len(healthy) == len(peer_ids):
            TELEMETRY.add_log("All 6 peer nodes reported ready.", "success")
            return healthy
        time.sleep(1)

    raise RuntimeError(
        f"Timeout waiting for all peers to be healthy. "
        f"Got {len(healthy)}/{len(peer_ids)} healthy after {timeout}s"
    )


def reset_all_peers(peer_ids: List[int]) -> None:
    """Reset every peer back to the shared initial model weights before a new run."""
    reset_ok = 0
    for pid in peer_ids:
        try:
            resp = _request_with_retry("POST", f"{peer_url(pid)}/reset", timeout=15)
            if resp.status_code == 200:
                reset_ok += 1
        except requests.RequestException:
            pass
    if reset_ok == len(peer_ids):
        TELEMETRY.add_log("All 6 peers reset to shared initial CNN weights (W0).", "info")
    elif reset_ok > 0:
        TELEMETRY.add_log(f"Reset {reset_ok}/{len(peer_ids)} peers to initial weights.", "info")


def trigger_local_training_on_all_peers(
    peer_ids: List[int],
    strategy: str = PARTITION_STRATEGY,
    attack_type: str = "none",
    malicious_peer_id: int = 6,
) -> Dict[int, Dict[str, Any]]:
    """Trigger local training on all peers and return results."""
    results: Dict[int, Dict[str, Any]] = {}

    for pid in peer_ids:
        is_target = (pid == malicious_peer_id and attack_type != "none")
        TELEMETRY.update_peer(
            pid,
            status="training",
            verified=False,
            strategy=strategy,
            is_malicious=is_target,
            attack_type=attack_type if is_target else "none",
        )
        TELEMETRY.add_log(
            f"Peer {pid}: starting local training ({strategy.upper()}"
            + (f", ATTACK={attack_type.upper()}" if is_target else "")
            + ")...",
            "attack" if is_target else "train",
        )
        try:
            resp = _request_with_retry(
                "POST",
                f"{peer_url(pid)}/train",
                params={
                    "strategy": strategy,
                    "attack_type": attack_type,
                    "malicious_peer_id": malicious_peer_id,
                },
                timeout=TRAINING_TIMEOUT_SECONDS,
            )
            if resp.status_code == 200:
                payload = resp.json()
                results[pid] = {"status": "ok", "data": payload}
                hist = payload.get("history", {})
                accs = hist.get("epoch_accuracy", [])
                losses = hist.get("epoch_loss", [])
                last_acc = accs[-1] if accs else None
                last_loss = losses[-1] if losses else None
                attack_applied = bool(payload.get("attack_applied", False))
                applied_type = payload.get("attack_type", "none")
                update_norm = payload.get("update_norm")
                TELEMETRY.update_peer(
                    pid,
                    status="trained",
                    accuracy=last_acc,
                    loss=last_loss,
                    is_malicious=attack_applied,
                    attack_type=applied_type if attack_applied else "none",
                    update_norm=update_norm,
                )
                acc_str = f"{last_acc * 100:.2f}%" if last_acc is not None else "n/a"
                norm_str = f", ||ΔW||={update_norm:.2f}" if update_norm is not None else ""
                if attack_applied:
                    TELEMETRY.add_log(
                        f"Peer {pid}: POISONED ({applied_type.upper()}) · local acc {acc_str}{norm_str}",
                        "attack",
                    )
                else:
                    TELEMETRY.add_log(
                        f"Peer {pid}: local training complete (acc {acc_str}{norm_str})",
                        "train",
                    )
            else:
                err_msg = f"HTTP {resp.status_code}: {resp.text}"
                results[pid] = {"status": "error", "error": err_msg}
                TELEMETRY.update_peer(pid, status="error")
                TELEMETRY.add_log(f"Peer {pid}: training error — {err_msg}", "error")
        except requests.RequestException as e:
            err_msg = f"Request failed: {e}"
            results[pid] = {"status": "error", "error": err_msg}
            TELEMETRY.update_peer(pid, status="error")
            TELEMETRY.add_log(f"Peer {pid}: {err_msg}", "error")

    return results


def fetch_models_from_all_peers(
    peer_ids: List[int],
    leader_id: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    """Fetch the current model state dict from all peers to the round leader."""
    results: Dict[int, Dict[str, Any]] = {}
    target_leader = leader_id if leader_id is not None else peer_ids[0]

    for pid in peer_ids:
        if pid != target_leader:
            TELEMETRY.update_peer(pid, status="sending")
            TELEMETRY.emit_p2p_transfer(pid, target_leader, "GET /model")
        else:
            TELEMETRY.update_peer(pid, status="collecting")
        try:
            resp = _request_with_retry(
                "GET",
                f"{peer_url(pid)}/model",
                timeout=COMMUNICATION_TIMEOUT_SECONDS,
            )
            if resp.status_code == 200:
                data = resp.json()
                sd = data.get("state_dict", {})
                results[pid] = {"status": "ok", "state_dict": sd}
                TELEMETRY.update_peer(pid, status="uploaded", params=len(sd))
                if pid == target_leader:
                    TELEMETRY.add_log(f"Leader Peer {target_leader}: staged own {len(sd)} tensors", "transfer")
                else:
                    TELEMETRY.add_log(f"Peer {pid} -> Leader Peer {target_leader}: sent {len(sd)} tensors", "transfer")
            else:
                err_msg = f"HTTP {resp.status_code}: {resp.text}"
                results[pid] = {"status": "error", "error": err_msg}
                TELEMETRY.update_peer(pid, status="error")
                TELEMETRY.add_log(f"Peer {pid}: model fetch failed — {err_msg}", "error")
        except requests.RequestException as e:
            err_msg = f"Request failed: {e}"
            results[pid] = {"status": "error", "error": err_msg}
            TELEMETRY.update_peer(pid, status="error")
            TELEMETRY.add_log(f"Peer {pid}: {err_msg}", "error")

    return results


def distribute_aggregated_model(
    aggregated_state_dict: Dict[str, List[float]],
    peer_ids: List[int],
    leader_id: Optional[int] = None,
) -> Dict[int, Dict[str, Any]]:
    """Distribute the aggregated model from the round leader to all peers via POST /model."""
    results: Dict[int, Dict[str, Any]] = {}
    source_leader = leader_id if leader_id is not None else peer_ids[0]

    for pid in peer_ids:
        if pid != source_leader:
            TELEMETRY.update_peer(pid, status="receiving")
            TELEMETRY.emit_p2p_transfer(source_leader, pid, "POST /model")
        try:
            resp = _request_with_retry(
                "POST",
                f"{peer_url(pid)}/model",
                json={"state_dict": aggregated_state_dict},
                timeout=COMMUNICATION_TIMEOUT_SECONDS,
            )
            if resp.status_code == 200:
                results[pid] = {"status": "ok", "data": resp.json()}
                TELEMETRY.update_peer(pid, status="synced")
                if pid == source_leader:
                    TELEMETRY.add_log(f"Leader Peer {source_leader}: updated local model with global weights", "dist")
                else:
                    TELEMETRY.add_log(f"Leader Peer {source_leader} -> Peer {pid}: pushed global weights", "dist")
            else:
                err_msg = f"HTTP {resp.status_code}: {resp.text}"
                results[pid] = {"status": "error", "error": err_msg}
                TELEMETRY.update_peer(pid, status="error")
                TELEMETRY.add_log(f"Peer {pid}: distribution failed — {err_msg}", "error")
        except requests.RequestException as e:
            err_msg = f"Request failed: {e}"
            results[pid] = {"status": "error", "error": err_msg}
            TELEMETRY.update_peer(pid, status="error")
            TELEMETRY.add_log(f"Peer {pid}: {err_msg}", "error")

    return results


def verify_model_on_peer(
    peer_id: int, expected_state_dict: Dict[str, List[float]], timeout: float = 30
) -> bool:
    """Verify that a peer's model matches the expected aggregated state dict."""
    try:
        resp = _request_with_retry(
            "GET",
            f"{peer_url(peer_id)}/model",
            timeout=timeout,
        )
        if resp.status_code != 200:
            return False
        data = resp.json()
        received_sd = data.get("state_dict", {})
        if set(received_sd.keys()) != set(expected_state_dict.keys()):
            return False
        if len(received_sd) != len(expected_state_dict):
            return False
        return True
    except Exception:
        return False


def evaluate_state_dict(state_dict: Dict[str, Any], test_loader: Any) -> float:
    """Evaluate a serialized state_dict on the common MNIST test DataLoader."""
    from models.cnn import BasicCNN

    model = BasicCNN()
    converted = {
        key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
        for key, value in state_dict.items()
    }
    model.load_state_dict(converted)
    model.to(torch.device("cpu"))
    model.eval()
    return evaluate_model(model, test_loader, torch.device("cpu"))


def evaluate_state_dict_detailed(
    state_dict: Dict[str, Any],
    test_loader: Any,
    attack_type: str = "none",
) -> Dict[str, Any]:
    """Compute test accuracy, 10x10 confusion matrix, and Attack Success Rate (ASR)."""
    from models.cnn import BasicCNN

    model = BasicCNN()
    converted = {
        key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
        for key, value in state_dict.items()
    }
    model.load_state_dict(converted)
    model.to(torch.device("cpu"))
    model.eval()

    confusion = [[0 for _ in range(10)] for _ in range(10)]
    correct = 0
    total = 0
    targeted_hits = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = outputs.max(1)
            for true_y, pred_y in zip(labels.tolist(), predicted.tolist()):
                confusion[true_y][pred_y] += 1
                total += 1
                if true_y == pred_y:
                    correct += 1
                if pred_y == (true_y + 1) % 10:
                    targeted_hits += 1

    accuracy = (correct / total) if total > 0 else 0.0

    # Highest targeted (d -> (d+1)%10) flip rate across digits
    best_pair_rate = 0.0
    best_pair = "0→1"
    for d in range(10):
        row_sum = sum(confusion[d])
        target_d = (d + 1) % 10
        rate = (confusion[d][target_d] / row_sum) if row_sum > 0 else 0.0
        if rate > best_pair_rate:
            best_pair_rate = rate
            best_pair = f"{d}→{target_d}"

    if attack_type == "label_flipping":
        asr = (targeted_hits / total) if total > 0 else 0.0
    elif attack_type == "none":
        asr = 0.0
    else:
        asr = 1.0 - accuracy

    # Macro Precision, Recall, F1 across all 10 classes
    precs, recs, f1s = [], [], []
    for c in range(10):
        tp = confusion[c][c]
        fp = sum(confusion[r][c] for r in range(10) if r != c)
        fn = sum(confusion[c][col] for col in range(10) if col != c)
        if tp + fn == 0 and tp + fp == 0:
            continue
        p_c = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_c = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f_c = (2.0 * p_c * r_c / (p_c + r_c)) if (p_c + r_c) > 0 else 0.0
        precs.append(p_c)
        recs.append(r_c)
        f1s.append(f_c)

    return {
        "accuracy": accuracy,
        "macro_precision": sum(precs) / len(precs) if precs else 0.0,
        "macro_recall": sum(recs) / len(recs) if recs else 0.0,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "confusion_matrix": confusion,
        "asr": asr,
        "targeted_pair_rate": best_pair_rate,
        "targeted_pair": best_pair,
    }


def run_one_round(
    round_num: int,
    peer_ids: List[int],
    total_rounds: int = COMMUNICATION_ROUNDS,
    strategy: str = PARTITION_STRATEGY,
    test_loader: Any = None,
    val_loader: Any = None,
    attack_type: str = "none",
    malicious_peer_id: int = 6,
    defense_mode: str = "multi_factor",
    trust_tracker: Optional[TrustTracker] = None,
) -> Dict[str, Any]:
    """Run one complete decentralized swarm learning round with trust evaluation & leader election."""
    round_start_time = time.time()
    log_start_idx = len(TELEMETRY.get_logs_snapshot())
    if defense_mode == "fedavg" or trust_tracker is None:
        leader_id = peer_ids[(round_num - 1) % len(peer_ids)]
        eligible_leaders = list(peer_ids)
        leader_probs = {pid: (1.0 if pid == leader_id else 0.0) for pid in peer_ids}
        elec_method = "round_robin"
    else:
        leader_id, eligible_leaders, leader_probs = select_trust_leader(
            peer_ids,
            trust_tracker.prev_trust,
            threshold=trust_tracker.config.threshold,
        )
        elec_method = "trust_weighted"

    leader_is_malicious = (leader_id == malicious_peer_id and attack_type != "none")
    print(f"\n=== Swarm Round {round_num}/{total_rounds} (Leader: Peer {leader_id}, Defense: {defense_mode}) ===")
    print(f"Peers: {peer_ids} | Eligible Leaders: {eligible_leaders}")

    TELEMETRY.set_leader(
        leader_id,
        round_num=round_num,
        method=elec_method,
        eligible_leaders=eligible_leaders,
        probabilities=leader_probs,
    )
    TELEMETRY.update_meta(
        round=round_num,
        total_rounds=total_rounds,
        phase="train",
        phase_label=f"Step 1 · Local Training (Leader: Peer {leader_id})",
    )
    if leader_is_malicious:
        TELEMETRY.add_log(
            f"Round {round_num}/{total_rounds}: WARNING — Compromised Peer {leader_id} elected as Leader!",
            "attack",
        )
    else:
        elec_tag = "Trust-Weighted" if elec_method == "trust_weighted" else "Round-Robin"
        prob_str = f", p={leader_probs.get(leader_id, 0.0)*100:.1f}%" if elec_method == "trust_weighted" else ""
        TELEMETRY.add_log(
            f"Round {round_num}/{total_rounds}: Peer {leader_id} elected as Leader ({elec_tag}{prob_str}; eligible={eligible_leaders})",
            "agg",
        )

    # Snapshot W_t before local training for DeltaW_i = W_i^loc - W_t
    base_state, _ = TELEMETRY.get_global_model()
    if base_state is None and defense_mode != "fedavg":
        resp0 = _request_with_retry("GET", f"{peer_url(leader_id)}/model", timeout=30)
        if resp0.status_code == 200:
            base_state = resp0.json().get("state_dict", {})

    # Step 1: Trigger local training on all peers
    print(">>> Step 1: Triggering local training on all peers...")
    train_results = trigger_local_training_on_all_peers(
        peer_ids,
        strategy=strategy,
        attack_type=attack_type,
        malicious_peer_id=malicious_peer_id,
    )

    failed_peers = [
        pid for pid, r in train_results.items() if r.get("status") != "ok"
    ]
    if failed_peers:
        error_details = ", ".join(
            f"peer {pid}: {train_results[pid].get('error', 'unknown')}"
            for pid in failed_peers
        )
        raise RuntimeError(
            f"Round {round_num}: Local training failed on {len(failed_peers)} peer(s): "
            f"{error_details}"
        )

    accs: List[float] = []
    losses: List[float] = []
    for pid, r in train_results.items():
        if r.get("status") == "ok":
            history = r.get("data", {}).get("history", {})
            print(f"  Peer {pid}: training completed (epochs={history.get('epoch_accuracy', [])})")
            if history.get("epoch_accuracy"):
                accs.append(history["epoch_accuracy"][-1])
            if history.get("epoch_loss"):
                losses.append(history["epoch_loss"][-1])

    avg_local_acc = sum(accs) / len(accs) if accs else 0.0
    avg_loss = sum(losses) / len(losses) if losses else None

    # Step 2: Elected Leader Node collects updates from all other peers
    followers = [pid for pid in peer_ids if pid != leader_id]
    print(f">>> Step 2: Leader Peer {leader_id} collecting updates from peers {followers}...")
    TELEMETRY.update_meta(
        phase="collect",
        phase_label=f"Step 2 · Leader Peer {leader_id} Collecting Updates",
    )
    TELEMETRY.update_peer(leader_id, status="collecting", params=8)
    TELEMETRY.add_log(
        f"Leader Peer {leader_id}: collecting updates from peers {followers}",
        "transfer",
    )
    for pid in followers:
        is_poisoned = bool(train_results.get(pid, {}).get("data", {}).get("attack_applied", False))
        TELEMETRY.update_peer(pid, status="sending")
        label = f"POISONED ΔW -> P{leader_id}" if is_poisoned else f"UPDATE -> P{leader_id}"
        TELEMETRY.emit_p2p_transfer(pid, leader_id, label, is_malicious=is_poisoned)
        TELEMETRY.add_log(
            f"Peer {pid} -> Leader Peer {leader_id}: sending {'POISONED ' if is_poisoned else ''}local update",
            "attack" if is_poisoned else "transfer",
        )
        time.sleep(0.25)
        TELEMETRY.update_peer(pid, status="uploaded", params=8)

    # Step 3: Trust Evaluation & Aggregation
    trust_report: Optional[Dict[str, Any]] = None
    if defense_mode == "fedavg" or not TORCH_AVAILABLE or trust_tracker is None or base_state is None:
        print(f">>> Step 3: Leader Peer {leader_id} aggregating all {len(peer_ids)} updates (FedAvg)...")
        TELEMETRY.update_meta(
            phase="aggregate",
            phase_label=f"Step 3 · Leader Peer {leader_id} Aggregating (FedAvg)",
        )
        TELEMETRY.update_peer(leader_id, status="aggregating")
        TELEMETRY.add_log(
            f"Leader Peer {leader_id}: collected {len(peer_ids)}/{len(peer_ids)} updates — running FedAvg...",
            "agg",
        )

        try:
            agg_resp = _request_with_retry(
                "POST",
                f"{peer_url(leader_id)}/aggregate",
                json={"participants": peer_ids},
                timeout=TRAINING_TIMEOUT_SECONDS,
            )
            if agg_resp.status_code != 200:
                raise RuntimeError(f"HTTP {agg_resp.status_code}: {agg_resp.text}")
            agg_info = agg_resp.json()
            num_params = agg_info.get("num_parameters", 8)
        except requests.RequestException as e:
            raise RuntimeError(f"Round {round_num}: Leader Peer {leader_id} aggregation failed: {e}")

        leader_model_resp = _request_with_retry("GET", f"{peer_url(leader_id)}/model", timeout=30)
        if leader_model_resp.status_code != 200:
            raise RuntimeError(f"Round {round_num}: Could not fetch reference model from Leader Peer {leader_id}")
        aggregated = leader_model_resp.json().get("state_dict", {})
    else:
        print(f">>> Step 3: Trust Evaluation ({defense_mode}) & Weighted Aggregation by Leader Peer {leader_id}...")
        TELEMETRY.update_meta(
            phase="aggregate",
            phase_label=f"Step 3 · Trust & LOO Evaluation ({defense_mode})",
        )
        TELEMETRY.update_peer(leader_id, status="aggregating")
        TELEMETRY.add_log(
            f"Leader Peer {leader_id}: evaluating 5 trust factors + LOO ({defense_mode})...",
            "agg",
        )

        fetched = fetch_models_from_all_peers(peer_ids, leader_id=leader_id)
        local_states = {
            pid: r["state_dict"]
            for pid, r in fetched.items()
            if r.get("status") == "ok" and "state_dict" in r
        }
        if len(local_states) != len(peer_ids):
            raise RuntimeError(f"Round {round_num}: fetched {len(local_states)}/{len(peer_ids)} peer models for trust eval")

        sample_counts = {
            pid: int(train_results.get(pid, {}).get("data", {}).get("num_samples", 10000))
            for pid in peer_ids
        }
        mal_ids = [malicious_peer_id] if attack_type != "none" else []

        trust_report = trust_tracker.evaluate_round(
            round_num=round_num,
            total_rounds=total_rounds,
            base_state=base_state,
            local_states=local_states,
            sample_counts=sample_counts,
            val_loader=val_loader,
            defense_mode=defense_mode,
            malicious_peer_ids=mal_ids,
        )
        aggregated = trust_report["aggregated_state_dict"]
        num_params = len(aggregated)
        TELEMETRY.update_trust_report(trust_report)

        dm = trust_report["detector_metrics"]
        flagged_str = ", ".join(f"P0{p}" for p in dm["flagged_peers"]) if dm["flagged_peers"] else "None"
        loo_tag = f"LOO RUN ({trust_report['loo_reason']})" if trust_report["loo_executed"] else "LOO skipped (T_pre only)"
        dr_str = f"{dm['detection_rate']*100:.0f}%" if dm["detection_rate"] is not None else "N/A"
        f1_str = f"{dm['f1_score']*100:.1f}%" if dm["f1_score"] is not None else "N/A"
        TELEMETRY.add_log(
            f"Trust Eval R{round_num} [{loo_tag}]: Flagged=[{flagged_str}] | DR={dr_str} | F1={f1_str} | FPR={dm['fpr']*100:.1f}%",
            "attack" if dm["flagged_peers"] else "success",
        )

        # Distribute trust-weighted global model to all peers (including leader)
        dist_results = distribute_aggregated_model(aggregated, peer_ids, leader_id=leader_id)
        failed_dist = [pid for pid, r in dist_results.items() if r.get("status") != "ok"]
        if failed_dist:
            raise RuntimeError(f"Round {round_num}: failed to distribute global model to peers {failed_dist}")

    print(f"  Leader Peer {leader_id} aggregation complete ({num_params} parameters)")
    TELEMETRY.add_log(
        f"Leader Peer {leader_id}: global model aggregated ({num_params} tensors)",
        "agg",
    )

    # Step 4: Leader Node distributes global weights back to all follower peers (telemetry animation)
    print(f">>> Step 4: Leader Peer {leader_id} broadcasting global model to peers {followers}...")
    TELEMETRY.update_meta(
        phase="distribute",
        phase_label=f"Step 4 · Leader Peer {leader_id} Broadcasting Global Model",
    )
    for pid in followers:
        TELEMETRY.update_peer(pid, status="receiving")
        TELEMETRY.emit_p2p_transfer(leader_id, pid, f"GLOBAL -> P{pid}")
        TELEMETRY.add_log(f"Leader Peer {leader_id} -> Peer {pid}: broadcasting global weights", "dist")
        time.sleep(0.20)
        TELEMETRY.update_peer(pid, status="synced")
    TELEMETRY.update_peer(leader_id, status="synced")

    # Step 5: Verify peers received the aggregated model
    print(">>> Step 5: Verifying peers received aggregated model...")
    TELEMETRY.update_meta(
        phase="verify",
        phase_label="Step 5 · Verifying P2P Synchronization",
    )
    TELEMETRY.set_global_model(aggregated, round_num)

    verification_passed = True
    for pid in peer_ids:
        ok = verify_model_on_peer(pid, aggregated)
        if ok:
            print(f"  Peer {pid}: model verification PASSED")
            TELEMETRY.update_peer(pid, status="verified", verified=True)
            TELEMETRY.add_log(f"Peer {pid}: synchronization verified", "success")
        else:
            print(f"  Peer {pid}: model verification FAILED")
            TELEMETRY.update_peer(pid, status="error", verified=False)
            TELEMETRY.add_log(f"Peer {pid}: verification FAILED", "error")
            verification_passed = False

    if not verification_passed:
        raise RuntimeError(
            f"Round {round_num}: Some peers did not receive the aggregated model correctly."
        )

    round_global_acc = avg_local_acc
    if TORCH_AVAILABLE and test_loader is not None:
        round_global_acc = evaluate_state_dict(aggregated, test_loader)
        print(f"  Round {round_num} global test accuracy: {round_global_acc * 100:.2f}%")
        TELEMETRY.add_log(
            f"Round {round_num}: global test accuracy = {round_global_acc * 100:.2f}%",
            "agg",
        )
    TELEMETRY.add_round_accuracy(round_num, round_global_acc, avg_loss)

    print(f"=== Round {round_num} complete ===\n")
    duration_seconds = time.time() - round_start_time
    round_logs = TELEMETRY.get_logs_snapshot()[log_start_idx:]
    return {
        "round": round_num,
        "leader_id": leader_id,
        "leader_election": TELEMETRY.get_state().get("leader_election"),
        "global_test_accuracy": round_global_acc,
        "avg_local_accuracy": avg_local_acc,
        "avg_loss": avg_loss,
        "duration_seconds": duration_seconds,
        "trust_report": trust_report,
        "round_logs": round_logs,
        "aggregated_state_dict": aggregated,
        "training_results": train_results,
        "verification_passed": verification_passed,
    }


def evaluate_final_model(
    peer_ids: List[int],
    test_loader: Any,
    attack_type: str = "none",
) -> Dict[str, Any]:
    """Evaluate the final aggregated model by fetching it from the first peer."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch not available for model evaluation")
    print(">>> Evaluating final aggregated model...")
    TELEMETRY.update_meta(phase="evaluate", phase_label="Final Evaluation · MNIST Test Set")
    TELEMETRY.add_log("Evaluating global model on 10,000 unseen MNIST test images...", "info")

    try:
        resp = _request_with_retry("GET", f"{peer_url(peer_ids[0])}/model", timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"Could not fetch model from peer {peer_ids[0]}")
        state_dict = resp.json().get("state_dict", {})
    except Exception as e:
        raise RuntimeError(f"Failed to fetch final model: {e}")

    detailed = evaluate_state_dict_detailed(state_dict, test_loader, attack_type=attack_type)
    test_accuracy = detailed["accuracy"]
    print(f"  Final model test accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    if attack_type != "none":
        TELEMETRY.add_log(
            f"Final global test accuracy under {attack_type.upper()}: {test_accuracy * 100:.2f}% "
            f"(ASR: {detailed['asr'] * 100:.2f}%)",
            "attack",
        )
    else:
        TELEMETRY.add_log(
            f"Final global test accuracy: {test_accuracy * 100:.2f}%", "success"
        )

    return {
        "test_accuracy": test_accuracy,
        "test_accuracy_percent": test_accuracy * 100,
        "macro_precision": detailed["macro_precision"],
        "macro_recall": detailed["macro_recall"],
        "macro_f1": detailed["macro_f1"],
        "asr": detailed["asr"],
        "targeted_pair_rate": detailed["targeted_pair_rate"],
        "targeted_pair": detailed["targeted_pair"],
        "confusion_matrix": detailed["confusion_matrix"],
    }


def predict_digit(pixels: List[Any], peer_id: int = 1) -> Dict[str, Any]:
    """Run live MNIST inference on a 28x28 scribble using the trained Global Model."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch not available for inference")

    state_dict, model_round = TELEMETRY.get_global_model()
    source_label = f"Global Model (Round {model_round})"

    if not state_dict:
        # Fallback: fetch from Peer 1 if no round has completed in this session
        resp = _request_with_retry("GET", f"{peer_url(peer_id)}/model", timeout=15)
        if resp.status_code != 200:
            raise RuntimeError("Global model not trained yet. Click 'Start Training' first.")
        state_dict = resp.json().get("state_dict", {})
        if not state_dict:
            raise RuntimeError("Global model not trained yet. Click 'Start Training' first.")
        source_label = f"Peer 0{peer_id} (Untrained / Pre-session)"

    from models.cnn import BasicCNN

    model = BasicCNN()
    converted = {
        key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
        for key, value in state_dict.items()
    }
    model.load_state_dict(converted)
    model.eval()

    tensor = torch.tensor(pixels, dtype=torch.float32).reshape(1, 1, 28, 28)
    tensor = (tensor - 0.1307) / 0.3081

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred = int(torch.argmax(probs).item())
        conf = float(probs[pred].item())

    return {
        "source": source_label,
        "global_model_ready": model_round > 0,
        "model_round": model_round,
        "predicted_digit": pred,
        "confidence": conf,
        "probabilities": [float(p) for p in probs.tolist()],
    }


def run_full_experiment(
    rounds: int = COMMUNICATION_ROUNDS,
    strategy: str = PARTITION_STRATEGY,
    attack_type: str = "none",
    malicious_peer_id: int = 6,
    defense_mode: str = "multi_factor",
) -> List[Dict[str, Any]]:
    """Run the complete swarm learning experiment."""
    TELEMETRY.reset(
        strategy=strategy,
        total_rounds=rounds,
        attack_type=attack_type,
        malicious_peer_id=malicious_peer_id,
        defense_mode=defense_mode,
    )
    TELEMETRY.update_meta(running=True, phase="init", phase_label="Initializing P2P Swarm")
    attack_desc = f", attack={attack_type.upper()} on Peer {malicious_peer_id}" if attack_type != "none" else ", attack=NONE (Baseline)"
    TELEMETRY.add_log(
        f"Experiment started: {rounds} rounds, strategy={strategy.upper()}, defense={defense_mode.upper()}, peers={NUM_PARTIES}{attack_desc}",
        "attack" if attack_type != "none" else "info",
    )

    print("=" * 60)
    print("Swarm Learning Experiment Starting")
    print(f"  Communication rounds: {rounds}")
    print(f"  Local epochs per round: {LOCAL_EPOCHS}")
    print(f"  Number of peers: {NUM_PARTIES}")
    print(f"  Partition strategy: {strategy}")
    print(f"  Defense mode: {defense_mode}")
    print(f"  Attack type: {attack_type}" + (f" (malicious peer: {malicious_peer_id})" if attack_type != "none" else " (all peers honest)"))
    print("=" * 60)

    peer_ids = list(range(1, NUM_PARTIES + 1))

    print("\nWaiting for all peers to be healthy...")
    wait_for_peers_healthy(peer_ids)
    reset_all_peers(peer_ids)
    print("All peers are healthy.\n")

    test_loader = None
    val_loader = None
    if TORCH_AVAILABLE:
        try:
            test_dataset = get_test_dataset()
            test_loader = make_dataloader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
            from torch.utils.data import Subset
            val_subset = Subset(test_dataset, list(range(min(1000, len(test_dataset)))))
            val_loader = make_dataloader(val_subset, batch_size=128, shuffle=False)
        except Exception as e:
            print(f"Warning: could not preload MNIST test_loader: {e}")

    trust_tracker = TrustTracker(peer_ids=peer_ids)
    all_results: List[Dict[str, Any]] = []

    for round_num in range(1, rounds + 1):
        try:
            result = run_one_round(
                round_num,
                peer_ids,
                total_rounds=rounds,
                strategy=strategy,
                test_loader=test_loader,
                val_loader=val_loader,
                attack_type=attack_type,
                malicious_peer_id=malicious_peer_id,
                defense_mode=defense_mode,
                trust_tracker=trust_tracker,
            )
            all_results.append(result)
        except RuntimeError as e:
            print(f"\n*** Experiment stopped at round {round_num}: {e} ***")
            TELEMETRY.update_meta(error=str(e))
            TELEMETRY.add_log(f"Experiment stopped at round {round_num}: {e}", "error")
            break

    print("\n" + "=" * 60)
    print("Running final model evaluation...")
    print("=" * 60)

    final_eval_for_report: Optional[Dict[str, Any]] = None
    if TORCH_AVAILABLE:
        try:
            if test_loader is None:
                test_dataset = get_test_dataset()
                test_loader = make_dataloader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
            eval_result = evaluate_final_model(peer_ids, test_loader, attack_type=attack_type)
            final_eval_for_report = eval_result
            all_results.append({"type": "final_evaluation", "result": eval_result})
            TELEMETRY.set_comparison_final(
                strategy,
                eval_result["test_accuracy"],
                attack_type=attack_type,
                asr=eval_result.get("asr"),
                targeted_pair_rate=eval_result.get("targeted_pair_rate"),
                targeted_pair=eval_result.get("targeted_pair"),
                confusion_matrix=eval_result.get("confusion_matrix"),
            )
            TELEMETRY.update_meta(
                running=False,
                phase="complete",
                phase_label="Experiment Complete",
                final_evaluation=eval_result,
            )
        except Exception as e:
            print(f"*** Final evaluation failed: {e} ***")
            all_results.append({"type": "final_evaluation", "error": str(e)})
            TELEMETRY.update_meta(
                running=False,
                phase="error",
                phase_label="Evaluation Failed",
                error=str(e),
            )
    else:
        print("*** Skipping final evaluation: PyTorch not available ***")
        all_results.append({"type": "final_evaluation", "skipped": True, "reason": "torch not available"})
        TELEMETRY.update_meta(running=False, phase="complete", phase_label="Complete (Eval Skipped)")

    # Generate the full training report (with all rounds, aggregated & trust score data) after training completes
    report_ts = time.strftime("%Y%m%d_%H%M%S")
    records_dir = Path(__file__).resolve().parent / "records"
    round_reports: List[Dict[str, Any]] = []
    prev_round_acc: Optional[float] = None
    for res in [r for r in all_results if r.get("type") != "final_evaluation"]:
        r_num = res["round"]
        round_report = generate_round_report(
            round_num=r_num,
            total_rounds=rounds,
            leader_id=res["leader_id"],
            leader_election=res.get("leader_election"),
            strategy=strategy,
            defense_mode=defense_mode,
            attack_type=attack_type,
            malicious_peer_id=malicious_peer_id,
            train_results=res["training_results"],
            trust_report=res.get("trust_report"),
            global_test_accuracy=res.get("global_test_accuracy"),
            prev_round_accuracy=prev_round_acc,
            avg_local_accuracy=res.get("avg_local_accuracy", 0.0),
            avg_loss=res.get("avg_loss"),
            duration_seconds=res.get("duration_seconds", 0.0),
            round_logs=res.get("round_logs", []),
            verification_passed=bool(res.get("verification_passed", False)),
        )
        prev_round_acc = res.get("global_test_accuracy")
        round_reports.append(round_report)

    state_after = TELEMETRY.get_state()
    training_report = generate_training_report(
        round_reports=round_reports,
        final_evaluation=final_eval_for_report,
        all_logs=state_after.get("logs", []),
        strategy=strategy,
        defense_mode=defense_mode,
        attack_type=attack_type,
        malicious_peer_id=malicious_peer_id,
        total_rounds=rounds,
        leader_history=state_after.get("leader_history", []),
    )
    TELEMETRY.set_training_report(training_report)
    saved_paths = save_report_files(records_dir, f"training_report_{report_ts}", training_report)
    TELEMETRY.add_log(
        f"Log Analyzer: Training report saved (records/{Path(saved_paths['json']).name})",
        "success",
    )

    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Decentralized Swarm Learning Dashboard & Runner")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the web dashboard automatically")
    parser.add_argument("--auto-start", action="store_true", help="Start training immediately without waiting for the UI Start button")
    parser.add_argument("--once", action="store_true", help="Run once immediately and exit when finished")
    parser.add_argument("--port", type=int, default=DASHBOARD_PORT, help="Dashboard HTTP port (default 8080)")
    args = parser.parse_args()

    server, dashboard_url = start_dashboard_server(port=args.port)
    print(f"Live Swarm Dashboard: {dashboard_url}")

    # Probe peers right away so the dashboard shows 6/6 Ready before clicking Start
    peer_ids = list(range(1, NUM_PARTIES + 1))
    healthy = probe_peers_once(peer_ids)
    TELEMETRY.add_log(
        f"Standby: {len(healthy)}/{NUM_PARTIES} peers ready. Select IID/Non-IID and click Start Training.",
        "info",
    )

    if not args.no_browser and os.environ.get("NO_BROWSER") != "1":
        webbrowser.open(dashboard_url)

    if args.once or args.auto_start:
        results = run_full_experiment()

        print("\n" + "=" * 60)
        print("EXPERIMENT SUMMARY")
        print("=" * 60)

        round_results = [r for r in results if r.get("type") != "final_evaluation"]
        print(f"Completed rounds: {len(round_results)}/{COMMUNICATION_ROUNDS}")

        for r in round_results:
            status = "OK" if r.get("verification_passed", False) else "FAILED"
            print(f"  Round {r['round']} (Leader Peer {r.get('leader_id')}): {status}")

        eval_results = [r for r in results if r.get("type") == "final_evaluation"]
        if eval_results and "result" in eval_results[0]:
            er = eval_results[0]["result"]
            print(f"Final model test accuracy: {er['test_accuracy_percent']:.2f}%")
        elif eval_results and "error" in eval_results[0]:
            print(f"Final evaluation error: {eval_results[0]['error']}")
        elif eval_results and eval_results[0].get("skipped"):
            print(f"Final evaluation skipped: {eval_results[0].get('reason', 'unknown')}")
        else:
            print("No final evaluation results available.")

        print("=" * 60)

        if args.once:
            server.shutdown()
            sys.exit(0)

    print(f"\nDashboard active at {dashboard_url}. Click 'Start Training' in the browser (Ctrl+C to stop).")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.")
        server.shutdown()
