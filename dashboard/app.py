"""Responsive live/replay interface for the Flower asynchronous experiment."""

from __future__ import annotations

import json
import html
import os
import signal
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots


st.set_page_config(page_title="Async FL research interface", layout="wide")
st.markdown(
    """
    <style>
    :root { --navy:#102a43; --blue:#2563eb; --teal:#0f766e; --muted:#52606d; --line:#d9e2ec; --panel:#f7faff; }
    .stApp { background: #f7f9fc; color: var(--navy); }
    [data-testid="stHeader"] { background: rgba(247,249,252,.96); }
    [data-testid="stSidebar"] { background: #eef4fb; border-right: 1px solid var(--line); }
    h1, h2, h3 { color: var(--navy); letter-spacing: -.02em; }
    h1 { font-size: 2.15rem !important; margin-bottom: .15rem !important; }
    h2 { font-size: 1.35rem !important; margin-top: .6rem !important; }
    h3 { font-size: 1.05rem !important; }
    [data-testid="stMetric"] { background: white; border: 1px solid var(--line); border-radius: 12px; padding: .8rem 1rem; box-shadow: 0 1px 2px rgba(16,42,67,.05); }
    [data-testid="stMetricLabel"] { color: var(--muted); font-size: .8rem; }
    [data-testid="stMetricValue"] { color: var(--navy); font-size: 1.45rem; }
    [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--line); }
    [data-baseweb="tab"] { color: var(--muted); font-weight: 600; padding: .65rem .9rem; }
    [aria-selected="true"] { color: var(--blue) !important; }
    .panel { background:white; border:1px solid var(--line); border-radius:14px; padding: .9rem 1rem; margin: .45rem 0 .8rem; }
    .subtle { color: var(--muted); font-size: .9rem; }
    .event-card { background:white; border:1px solid var(--line); border-left:5px solid var(--blue); border-radius:10px; padding:.6rem .8rem; margin:.35rem 0; }
    .event-meta { color:var(--muted); font-size:.82rem; }
    .fl-workflow-card, .cnn-architecture-card { width:100%; overflow:hidden; border-radius:16px; margin:.35rem 0 1rem; }
    .fl-workflow-card svg, .cnn-architecture-card svg { width:100%; height:auto; display:block; }
    .fl-workflow-card svg { max-height:420px; }
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Asynchronous Federated Learning")
st.caption("Flower execution  ·  application-level connectivity controls  ·  recorded outcomes are never smoothed or fabricated")

ROOT = Path(__file__).resolve().parents[1]
FORMAL_ROOT = ROOT / "results" / "formal_stage3_seeded"
FORMAL_ANALYSIS_DIR = ROOT / "results" / "formal_stage4_analysis"
LIVE_DIR = ROOT / "results" / "flower_live"
OUTPUT_PATH = LIVE_DIR / "events.jsonl"
CONTROL_PATH = LIVE_DIR / "control.json"
PID_PATH = LIVE_DIR / "demo.pid"
STATUS_PATH = LIVE_DIR / "run_status.json"
MANIFEST_PATH = LIVE_DIR / "run_manifest.json"
CHECKPOINT_PATH = LIVE_DIR / "global_model_final.pt"
PROCESS_LOG = LIVE_DIR / "flower_process.log"
LIVE_DIR.mkdir(parents=True, exist_ok=True)
CLIENT_IDS = [f"client_{index}" for index in range(3)]


def read_pid() -> int | None:
    try:
        return int(PID_PATH.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def process_running() -> bool:
    pid = read_pid()
    if pid is None:
        return False
    try:
        waited_pid, wait_status = os.waitpid(pid, os.WNOHANG)
        if waited_pid == pid:
            PID_PATH.unlink(missing_ok=True)
            if read_status().get("status") in {"starting", "running"}:
                exit_code = os.waitstatus_to_exitcode(wait_status)
                STATUS_PATH.write_text(json.dumps({"status": "failed", "exit_code": exit_code}) + "\n", encoding="utf-8")
            return False
    except (ChildProcessError, OSError):
        pass
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        PID_PATH.unlink(missing_ok=True)
        return False
    except PermissionError:
        return True


def read_status() -> dict:
    try:
        payload = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def archive_previous_live_run() -> Path | None:
    if not OUTPUT_PATH.exists():
        return None
    history = LIVE_DIR / "history"
    history.mkdir(parents=True, exist_ok=True)
    destination = history / time.strftime("%Y%m%d-%H%M%S")
    destination.mkdir(exist_ok=True)
    for path in (OUTPUT_PATH, MANIFEST_PATH, CHECKPOINT_PATH, STATUS_PATH, PROCESS_LOG):
        if path.exists():
            shutil.copy2(path, destination / path.name)
    return destination


def clear_current_live_state() -> None:
    """Clear only the live display files; archived runs are never removed."""
    for path in (OUTPUT_PATH, MANIFEST_PATH, CHECKPOINT_PATH, STATUS_PATH, PROCESS_LOG):
        path.unlink(missing_ok=True)


def write_control(states: dict[str, str]) -> None:
    temporary = CONTROL_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps({"clients": states}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(CONTROL_PATH)


def read_control() -> dict[str, str]:
    defaults = {client_id: "connected" for client_id in CLIENT_IDS}
    try:
        payload = json.loads(CONTROL_PATH.read_text(encoding="utf-8"))
        requested = payload.get("clients", payload)
    except (OSError, json.JSONDecodeError):
        return defaults
    return {client_id: requested.get(client_id, "connected") for client_id in CLIENT_IDS}


def read_events() -> pd.DataFrame:
    if not OUTPUT_PATH.exists():
        return pd.DataFrame()
    rows = []
    for line in OUTPUT_PATH.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows)


def start_demo(max_updates: int, duration: int, epochs: int, communication_delay: float) -> bool:
    if process_running():
        return False
    LIVE_DIR.mkdir(parents=True, exist_ok=True)
    archived = archive_previous_live_run()
    clear_current_live_state()
    write_control({client_id: "connected" for client_id in CLIENT_IDS})
    STATUS_PATH.write_text(json.dumps({"status": "starting", "started_at": time.time()}) + "\n", encoding="utf-8")
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONPATH": str(ROOT),
            "FLOWER_OUTPUT": str(OUTPUT_PATH),
            "FLOWER_CONTROL": str(CONTROL_PATH),
            "FLOWER_MAX_UPDATES": str(max_updates),
            "FLOWER_RUN_DURATION": str(duration),
            "FLOWER_LOCAL_EPOCHS": str(epochs),
            "FLOWER_COMMUNICATION_DELAY": str(communication_delay),
            "FLOWER_CHECKPOINT": str(CHECKPOINT_PATH),
            "FLOWER_MANIFEST": str(MANIFEST_PATH),
            "FLOWER_STATUS": str(STATUS_PATH),
        }
    )
    log_handle = PROCESS_LOG.open("w", encoding="utf-8")
    try:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "experiments" / "run_flower_normal.py")],
            cwd=ROOT,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    except OSError as exc:
        if archived is not None:
            for name in ("events.jsonl", "run_manifest.json", "global_model_final.pt", "run_status.json", "flower_process.log"):
                source = archived / name
                if source.exists():
                    shutil.copy2(source, LIVE_DIR / name)
        STATUS_PATH.write_text(json.dumps({"status": "failed", "error": str(exc), "failed_at": time.time()}) + "\n", encoding="utf-8")
        return False
    finally:
        log_handle.close()
    PID_PATH.write_text(str(process.pid) + "\n", encoding="utf-8")
    return True


def stop_demo() -> None:
    pid = read_pid()
    if pid is None:
        return
    STATUS_PATH.write_text(json.dumps({"status": "cancelled", "cancelled_at": time.time()}) + "\n", encoding="utf-8")
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        pass
    PID_PATH.unlink(missing_ok=True)


def network_figure(states: dict[str, str]) -> go.Figure:
    colors = {"connected": "#16a34a", "training": "#2563eb", "waiting": "#64748b", "finished": "#0f766e", "disconnected": "#dc2626", "delayed": "#d97706", "buffered": "#9333ea"}
    x = [0.5, 0.1, 0.1, 0.1]
    y = [0.5, 0.85, 0.5, 0.15]
    labels = ["Flower server"] + [f"{client_id}\n{states[client_id]}" for client_id in CLIENT_IDS]
    node_colors = ["#0f172a"] + [colors.get(states[client_id], "#64748b") for client_id in CLIENT_IDS]
    edge_x, edge_y = [], []
    for client_x, client_y in zip(x[1:], y[1:]):
        edge_x += [x[0], client_x, None]
        edge_y += [y[0], client_y, None]
    figure = go.Figure()
    figure.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line={"color": "#94a3b8", "width": 2}, hoverinfo="skip"))
    figure.add_trace(go.Scatter(x=x, y=y, mode="markers+text", text=labels, textposition="bottom center", marker={"size": 42, "color": node_colors, "line": {"color": "white", "width": 2}}, hovertemplate="%{text}<extra></extra>"))
    figure.update_layout(height=330, margin={"l": 10, "r": 10, "t": 10, "b": 50}, xaxis={"visible": False}, yaxis={"visible": False}, showlegend=False, plot_bgcolor="white")
    return figure


EVENT_PRESENTATION = {
    "global_validation": ("📊", "Initial global validation", "#2563eb"),
    "model_download_requested": ("⬇️", "Model sent to client", "#2563eb"),
    "update_accepted": ("✅", "Update accepted", "#16a34a"),
    "update_rejected": ("⚠️", "Update rejected", "#dc2626"),
    "update_buffered": ("🟣", "Update buffered", "#9333ea"),
    "connectivity_changed": ("🔌", "Connectivity changed", "#d97706"),
    "recovery_completed": ("♻️", "Recovery completed", "#0891b2"),
    "communication_delay": ("⏱️", "Communication delay", "#d97706"),
    "training_job_completed": ("🧠", "Local training completed", "#2563eb"),
    "experiment_configuration": ("⚙️", "Experiment configured", "#64748b"),
    "final_test_evaluation": ("🏁", "Experiment completed", "#0f766e"),
}

IMPORTANT_EVENTS = {
    "global_validation",
    "update_accepted",
    "update_rejected",
    "update_buffered",
    "connectivity_changed",
    "recovery_completed",
    "communication_delay",
    "training_job_completed",
    "final_test_evaluation",
}


def _present(value: object) -> bool:
    return value is not None and not pd.isna(value)


def _event_details(row: pd.Series) -> str:
    event = str(row.get("event", "event"))
    if event == "update_accepted":
        parts = []
        if _present(row.get("server_version_before")) and _present(row.get("server_version_after")):
            parts.append(f"model v{int(row['server_version_before'])} → v{int(row['server_version_after'])}")
        if _present(row.get("client_base_version")):
            parts.append(f"base v{int(row['client_base_version'])}")
        if _present(row.get("staleness")):
            parts.append(f"staleness {int(row['staleness'])}")
        if _present(row.get("aggregation_weight")):
            parts.append(f"weight {float(row['aggregation_weight']):.3f}")
        return " · ".join(parts)
    if event == "update_rejected":
        return str(row.get("reason", "Update did not pass validation")) if _present(row.get("reason")) else "Update did not pass validation"
    if event == "connectivity_changed":
        state = row.get("connectivity_state")
        return f"Connectivity is now {str(state).replace('_', ' ')}" if _present(state) else "Connectivity state changed"
    if event == "update_buffered":
        base = f"base v{int(row['client_base_version'])}" if _present(row.get("client_base_version")) else "original base version retained"
        return f"Completed reply retained at the server ({base})"
    if event == "recovery_completed":
        latency = row.get("reconnection_to_first_accepted_update_seconds")
        return f"Buffered update accepted after {float(latency):.2f}s" if _present(latency) else "Buffered update accepted after reconnection"
    if event == "communication_delay":
        delay = row.get("communication_delay_seconds")
        return f"Simulated delay {float(delay):.2f}s" if _present(delay) else "Simulated communication delay recorded"
    if event == "global_validation":
        accuracy = row.get("validation_accuracy")
        loss = row.get("validation_loss")
        parts = ["global model v0"]
        if _present(accuracy):
            parts.append(f"accuracy {float(accuracy) * 100:.1f}%")
        if _present(loss):
            parts.append(f"loss {float(loss):.4f}")
        return " · ".join(parts)
    if event == "final_test_evaluation":
        accuracy = row.get("test_accuracy")
        loss = row.get("test_loss")
        version = f"global model v{int(row['server_version'])}" if _present(row.get("server_version")) else "final global model"
        parts = [version]
        if _present(accuracy):
            parts.append(f"test accuracy {float(accuracy) * 100:.1f}%")
        if _present(loss):
            parts.append(f"test loss {float(loss):.4f}")
        return " · ".join(parts)
    if event == "model_download_requested":
        base = row.get("client_base_version")
        return f"Client received global model v{int(base)}" if _present(base) else "Client received a global model"
    return event.replace("_", " ").capitalize()


def event_feed(events: pd.DataFrame, selected_events: list[str], selected_clients: list[str], show_all: bool, recent_limit: int) -> list[dict[str, str]]:
    if events.empty or "event" not in events:
        return []
    filtered = events[events["event"].isin(selected_events)].copy()
    if selected_clients and "client_id" in filtered:
        # Server-level events have no client_id and must remain visible.
        filtered = filtered[filtered["client_id"].isna() | filtered["client_id"].isin(selected_clients)]
    if not show_all:
        filtered = filtered.tail(recent_limit)
    feed = []
    for _, row in filtered.iloc[::-1].iterrows():
        event = str(row.get("event", "event"))
        icon, title, color = EVENT_PRESENTATION.get(event, ("•", event.replace("_", " ").title(), "#64748b"))
        elapsed = row.get("elapsed_seconds")
        timestamp = f"{float(elapsed):.1f}s" if _present(elapsed) else "time unavailable"
        client = row.get("client_id")
        feed.append({
            "icon": icon,
            "title": title,
            "color": color,
            "timestamp": timestamp,
            "client": str(client) if _present(client) else "Server",
            "details": _event_details(row),
        })
    return feed


def display_status(status: str) -> str:
    labels = {
        "completed": "Completed",
        "time_budget_expired": "Time budget expired",
        "cancelled": "Cancelled",
        "failed": "Failed",
        "running": "Running",
        "starting": "Starting",
        "not_started": "Not started",
        "idle": "Idle",
    }
    return labels.get(status, status.replace("_", " ").title())


def derive_states(events: pd.DataFrame, control: dict[str, str], max_updates: int) -> dict[str, str]:
    states = {client_id: control.get(client_id, "connected") for client_id in CLIENT_IDS}
    if events.empty or "client_id" not in events:
        return states
    for client_id in CLIENT_IDS:
        if states[client_id] == "disconnected" or states[client_id] == "delayed":
            continue
        client_events = events[events["client_id"] == client_id]
        if client_events.empty:
            continue
        last = client_events.iloc[-1]["event"]
        if last == "model_download_requested":
            states[client_id] = "training"
        elif last == "update_buffered":
            states[client_id] = "buffered"
        accepted_count = int((client_events["event"] == "update_accepted").sum()) if "event" in client_events else 0
        if accepted_count >= max_updates:
            states[client_id] = "finished"
        elif last in {"update_accepted", "recovery_completed"}:
            states[client_id] = "waiting"
        elif last == "training_job_completed":
            states[client_id] = "waiting"
    return states


CLIENT_COLORS = {"client_0": "#2563eb", "client_1": "#16a34a", "client_2": "#9333ea"}
CONNECTIVITY_COLORS = {"disconnected": "#dc2626", "delayed": "#d97706", "connected": "#16a34a"}


def _timed_events(events: pd.DataFrame) -> pd.DataFrame:
    if events.empty or "elapsed_seconds" not in events:
        return pd.DataFrame()
    timed = events.copy()
    timed["elapsed_seconds"] = pd.to_numeric(timed["elapsed_seconds"], errors="coerce")
    return timed.dropna(subset=["elapsed_seconds"]).sort_values("elapsed_seconds")


def _connectivity_intervals(events: pd.DataFrame, client_id: str, end_time: float) -> list[tuple[float, float, str]]:
    timed = _timed_events(events)
    if timed.empty or "client_id" not in timed:
        return []
    client_events = timed[timed["client_id"] == client_id]
    transitions = client_events[client_events["event"] == "connectivity_changed"]
    intervals = []
    for index, (_, row) in enumerate(transitions.iterrows()):
        start = float(row["elapsed_seconds"])
        end = float(transitions.iloc[index + 1]["elapsed_seconds"]) if index + 1 < len(transitions) else end_time
        state = str(row.get("connectivity_state", ""))
        if state in {"disconnected", "delayed"} and end >= start:
            intervals.append((start, end, state))
    return intervals


def participation_figure(events: pd.DataFrame) -> go.Figure | None:
    timed = _timed_events(events)
    if timed.empty or "event" not in timed or "client_id" not in timed:
        return None
    end_time = float(timed["elapsed_seconds"].max())
    figure = go.Figure()
    has_updates = False
    for client_id in CLIENT_IDS:
        client_events = timed[timed["client_id"] == client_id]
        if client_events.empty:
            continue
        cumulative = 0
        x_values, y_values, hover_events = [], [], []
        for _, row in client_events.iterrows():
            x_values.append(float(row["elapsed_seconds"]))
            if row.get("event") == "update_accepted":
                cumulative += 1
            y_values.append(cumulative)
            hover_events.append(str(row.get("event", "event")).replace("_", " "))
        if not x_values:
            continue
        has_updates = has_updates or cumulative > 0
        figure.add_trace(go.Scatter(
            x=x_values,
            y=y_values,
            mode="lines+markers",
            name=client_id,
            line={"color": CLIENT_COLORS.get(client_id, "#64748b"), "width": 3, "shape": "hv"},
            marker={"size": 7},
            customdata=hover_events,
            hovertemplate=f"{client_id}<br>Elapsed: %{{x:.2f}}s<br>Accepted updates: %{{y}}<br>Recorded event: %{{customdata}}<extra></extra>",
        ))
        for start, end, state in _connectivity_intervals(events, client_id, end_time):
            figure.add_vrect(
                x0=start,
                x1=end,
                fillcolor=CONNECTIVITY_COLORS[state],
                opacity=0.12,
                line_width=0,
                annotation_text=f"{client_id}: {state}",
                annotation_position="top left",
            )
        recoveries = client_events[client_events["event"] == "recovery_completed"]
        for _, row in recoveries.iterrows():
            figure.add_annotation(
                x=float(row["elapsed_seconds"]),
                y=1.02,
                yref="paper",
                text=f"♻ {client_id} recovered",
                showarrow=True,
                arrowhead=2,
                arrowcolor="#0891b2",
                font={"color": "#0891b2", "size": 11},
            )
    if not has_updates:
        return None
    figure.update_layout(
        height=420,
        margin={"l": 55, "r": 20, "t": 40, "b": 55},
        xaxis_title="Elapsed time (seconds)",
        yaxis_title="Cumulative accepted updates",
        yaxis={"dtick": 1, "rangemode": "tozero"},
        hovermode="x unified",
        legend_title="Client",
    )
    return figure


def connectivity_timeline_figure(events: pd.DataFrame) -> go.Figure | None:
    timed = _timed_events(events)
    if timed.empty or "client_id" not in timed:
        return None
    end_time = float(timed["elapsed_seconds"].max())
    figure = go.Figure()
    state_seen: set[str] = set()
    has_state = False
    for position, client_id in enumerate(CLIENT_IDS):
        client_events = timed[timed["client_id"] == client_id]
        state_events = []
        for _, row in client_events.iterrows():
            if row.get("event") == "model_download_requested" and _present(row.get("state")):
                state_events.append((float(row["elapsed_seconds"]), str(row["state"])))
            elif row.get("event") == "connectivity_changed" and _present(row.get("connectivity_state")):
                state_events.append((float(row["elapsed_seconds"]), str(row["connectivity_state"])))
        state_events.sort(key=lambda item: item[0])
        for index, (start, state) in enumerate(state_events):
            end = state_events[index + 1][0] if index + 1 < len(state_events) else end_time
            if end < start:
                continue
            has_state = True
            figure.add_trace(go.Scatter(
                x=[start, end],
                y=[client_id, client_id],
                mode="lines",
                name=state,
                legendgroup=state,
                showlegend=state not in state_seen,
                line={"color": CONNECTIVITY_COLORS.get(state, "#64748b"), "width": 12},
                hovertemplate=f"{client_id}<br>{state}<br>%{{x:.2f}}s<extra></extra>",
            ))
            state_seen.add(state)
    if not has_state:
        return None
    figure.update_layout(
        height=150,
        margin={"l": 85, "r": 20, "t": 15, "b": 40},
        xaxis_title="Elapsed time (seconds)",
        yaxis_title="Client",
        xaxis={"matches": "x"},
        showlegend=True,
        legend_title="Observed state",
    )
    return figure


def _json_file(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _event_file(path: Path) -> pd.DataFrame:
    try:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        rows = []
    return pd.DataFrame([row for row in rows if isinstance(row, dict)])


def discover_runs() -> list[dict]:
    """Discover recorded runs without changing or creating experiment outputs."""
    runs: list[dict] = []

    def add_fl(path: Path, label: str, kind: str, run_dir: Path | None = None) -> None:
        if not path.exists():
            return
        directory = run_dir or path.parent
        manifest_path = directory / "run_manifest.json"
        manifest = _json_file(manifest_path)
        scenario = _json_file(directory / "scenario.json")
        runs.append({
            "key": f"fl:{path}", "label": label, "kind": kind,
            "events_path": path, "directory": directory,
            "manifest": manifest, "scenario": scenario,
        })

    add_fl(OUTPUT_PATH, "Live current run", "live", LIVE_DIR)
    history_dir = LIVE_DIR / "history"
    for path in sorted(history_dir.glob("*/events.jsonl"), reverse=True):
        add_fl(path, f"Manual demonstration · {path.parent.name}", "manual", path.parent)
    automated_dir = ROOT / "results" / "automated"
    for path in sorted(automated_dir.glob("scenario_*/events.jsonl")):
        add_fl(path, path.parent.name.replace("_", " · "), "automated", path.parent)
    for directory in (ROOT / "results" / "review_recovery", ROOT / "results" / "review_verify", ROOT / "results" / "flower_normal"):
        add_fl(directory / "events.jsonl", f"Historical run · {directory.name}", "historical", directory)

    central_dir = ROOT / "results" / "centralised"
    for path in sorted(central_dir.glob("*/metrics.json"), reverse=True):
        metrics = _json_file(path)
        configuration = metrics.get("configuration", {})
        seed = configuration.get("seed", path.parent.name)
        runs.append({"key": f"central:{path}", "label": f"Centralised baseline · seed {seed}",
                     "kind": "centralised", "metrics_path": path, "directory": path.parent,
                     "metrics": metrics, "manifest": configuration, "scenario": {}})
    return runs


def _run_events(run: dict) -> pd.DataFrame:
    return _event_file(run["events_path"]) if run.get("events_path") else pd.DataFrame()


def _last_metric(events: pd.DataFrame, event_name: str, field: str) -> object:
    if events.empty or "event" not in events or field not in events:
        return None
    rows = events[events["event"] == event_name]
    return rows.iloc[-1].get(field) if not rows.empty else None


def _client_events(events: pd.DataFrame, client_id: str) -> pd.DataFrame:
    if events.empty or "client_id" not in events:
        return pd.DataFrame()
    return events[events["client_id"] == client_id]


def _control_at(events: pd.DataFrame) -> dict[str, str]:
    control = {client_id: "connected" for client_id in CLIENT_IDS}
    if events.empty or "event" not in events or "client_id" not in events:
        return control
    for client_id in CLIENT_IDS:
        changes = events[(events["client_id"] == client_id) & (events["event"] == "connectivity_changed")]
        if not changes.empty and _present(changes.iloc[-1].get("connectivity_state")):
            control[client_id] = str(changes.iloc[-1]["connectivity_state"])
    return control


def _svg_text(value: object) -> str:
    return html.escape(str(value))


def workflow_svg(events: pd.DataFrame, control: dict[str, str] | None = None, max_updates: int = 10, run_active: bool = False) -> str:
    """Render the shared live/replay institution-card diagram from recorded events."""
    control = control or {client_id: "connected" for client_id in CLIENT_IDS}
    states = derive_states(events, control, max_updates)
    accepted = events[events["event"] == "update_accepted"] if not events.empty and "event" in events else pd.DataFrame()
    version = int(pd.to_numeric(accepted.get("server_version_after", pd.Series(dtype=float)), errors="coerce").max()) if not accepted.empty else 0
    latest_accepted = accepted.iloc[-1] if not accepted.empty else None
    highlighted_client = str(latest_accepted.get("client_id")) if latest_accepted is not None else None
    highlighted_update = str(latest_accepted.get("update_id")) if latest_accepted is not None and _present(latest_accepted.get("update_id")) else ""
    palette = {"connected": ("#e8f1ff", "#2563eb"), "training": ("#d9f7f1", "#0f766e"), "waiting": ("#eef2f7", "#52606d"), "finished": ("#dff5e8", "#15803d"), "disconnected": ("#fee2e2", "#dc2626"), "delayed": ("#fff1d6", "#b45309"), "buffered": ("#f1e5ff", "#7e22ce")}
    positions = {"client_0": 170, "client_1": 450, "client_2": 730}
    svg = ["<div class='fl-workflow-card'><svg viewBox='0 0 900 420' role='img' aria-label='Asynchronous Flower server and three simulated healthcare institutions' xmlns='http://www.w3.org/2000/svg'>"]
    svg.append("<defs><marker id='download-arrow' markerWidth='8' markerHeight='8' refX='7' refY='3' orient='auto'><path d='M0,0 L8,3 L0,6 z' fill='#2563eb'/></marker><marker id='upload-arrow' markerWidth='8' markerHeight='8' refX='7' refY='3' orient='auto'><path d='M0,0 L8,3 L0,6 z' fill='#0f766e'/></marker></defs>")
    svg.append("<rect x='8' y='8' width='884' height='404' rx='22' fill='#f8fafc' stroke='#d9e2ec'/>")
    svg.append("<text x='450' y='27' text-anchor='middle' font-family='Arial,sans-serif' font-size='15' font-weight='700' fill='#102a43'>Recorded asynchronous workflow</text><text x='450' y='44' text-anchor='middle' font-family='Arial,sans-serif' font-size='11' fill='#52606d'>Three simulated healthcare institutions · private client data · independent update acceptance</text>")
    # Parallel communication lanes: blue downloads descend, teal uploads ascend.
    for client_id, x in positions.items():
        client_events = _client_events(events, client_id)
        last_event = str(client_events.iloc[-1].get("event")) if not client_events.empty else ""
        state = states[client_id]
        stroke = palette.get(state, palette["waiting"])[1]
        download_opacity = "1" if last_event == "model_download_requested" else ".22"
        upload_opacity = "1" if last_event in {"training_job_completed", "update_accepted", "update_buffered"} else ".22"
        server_download_x = 420 + (x - 450) * .12
        client_download_x = x - 28
        client_upload_x = x + 28
        server_upload_x = 480 + (x - 450) * .12
        svg.append(f"<path d='M {server_download_x:.0f} 136 L {client_download_x:.0f} 215' fill='none' stroke='#2563eb' stroke-width='3' stroke-dasharray='8 7' opacity='{download_opacity}' marker-end='url(#download-arrow)'/>")
        svg.append(f"<path d='M {client_upload_x:.0f} 215 L {server_upload_x:.0f} 136' fill='none' stroke='#0f766e' stroke-width='3' opacity='{upload_opacity}' marker-end='url(#upload-arrow)'/>")
        if state in {"disconnected", "delayed"}:
            svg.append(f"<path d='M {x - 42} 190 L {x + 42} 190' stroke='{stroke}' stroke-width='5' stroke-linecap='round'/>")

    # Central Flower server card with a compact CNN icon.
    svg.append("<rect x='315' y='55' width='270' height='83' rx='20' fill='#102a43' stroke='#38bdf8' stroke-width='4'/>")
    for idx, height in enumerate((22, 18, 14, 10)):
        svg.append(f"<rect x='{400 + idx * 17}' y='{75 - height / 2:.0f}' width='11' height='{height}' rx='3' fill='#93c5fd'/>")
    svg.append(f"<text x='450' y='101' text-anchor='middle' font-family='Arial,sans-serif' font-size='14' font-weight='700' fill='white'>FLOWER SERVER</text><text x='450' y='117' text-anchor='middle' font-family='Arial,sans-serif' font-size='12' fill='#dbeafe'>GLOBAL MODEL · v{version}</text>")
    if latest_accepted is not None and highlighted_update:
        aggregation_label = "Aggregating" if run_active else "Last accepted update"
        aggregation_client = _svg_text(str(latest_accepted.get("client_id", "client")))
        svg.append(f"<text x='450' y='130' text-anchor='middle' font-family='Arial,sans-serif' font-size='10' font-weight='700' fill='#99f6e4'>{aggregation_label}: {aggregation_client} · {_svg_text(highlighted_update)}</text>")

    for client_id, x in positions.items():
        client_events = _client_events(events, client_id)
        state = states[client_id]
        fill, stroke = palette.get(state, palette["waiting"])
        base = _last_metric(client_events, "model_download_requested", "client_base_version")
        accepted_count = int((client_events["event"] == "update_accepted").sum()) if not client_events.empty and "event" in client_events else 0
        downloaded = f"v{int(base)}" if _present(base) else "Model not yet downloaded"
        last_accepted = client_events[client_events["event"] == "update_accepted"].iloc[-1] if not client_events.empty and "event" in client_events and not client_events[client_events["event"] == "update_accepted"].empty else None
        last_staleness = f"{int(last_accepted['staleness'])}" if last_accepted is not None and _present(last_accepted.get("staleness")) else "—"
        last_weight = f"{float(last_accepted['aggregation_weight']):.3f}" if last_accepted is not None and _present(last_accepted.get("aggregation_weight")) else "—"
        svg.append(f"<rect x='{x - 112}' y='215' width='224' height='151' rx='18' fill='{fill}' stroke='{stroke}' stroke-width='4'/>")
        # Hospital building icon with a cross, plus a small local CNN motif.
        svg.append(f"<rect x='{x - 77}' y='241' width='42' height='30' rx='3' fill='{stroke}'/><path d='M{x - 84} 241 L{x - 56} 223 L{x - 28} 241Z' fill='{stroke}'/><rect x='{x - 63}' y='249' width='12' height='12' fill='white'/><rect x='{x - 67}' y='253' width='20' height='4' fill='white'/>")
        for idx, height in enumerate((29, 23, 17, 12)):
            svg.append(f"<rect x='{x + 12 + idx * 14}' y='{255 - height / 2:.0f}' width='8' height='{height}' rx='2' fill='{stroke}'/>")
        svg.append(f"<text x='{x}' y='283' text-anchor='middle' font-family='Arial,sans-serif' font-size='15' font-weight='700' fill='#102a43'>{_svg_text(client_id.replace('_', ' ').title())}</text><text x='{x}' y='299' text-anchor='middle' font-family='Arial,sans-serif' font-size='10' fill='#334e68'>Simulated healthcare institution</text><text x='{x}' y='315' text-anchor='middle' font-family='Arial,sans-serif' font-size='10' fill='#52606d'>Local CNN · {_svg_text(downloaded)}</text><text x='{x}' y='330' text-anchor='middle' font-family='Arial,sans-serif' font-size='10' fill='#52606d'>{accepted_count} accepted · private data</text><text x='{x}' y='346' text-anchor='middle' font-family='Arial,sans-serif' font-size='9' fill='#52606d'>Last accepted: staleness {last_staleness} · weight {last_weight}</text><text x='{x}' y='359' text-anchor='middle' font-family='Arial,sans-serif' font-size='12' font-weight='700' fill='{stroke}'>{_svg_text(state.title())}</text>")
    svg.append("<line x1='160' y1='385' x2='195' y2='385' stroke='#2563eb' stroke-width='3' stroke-dasharray='8 7'/><text x='204' y='389' font-family='Arial,sans-serif' font-size='11' fill='#52606d'>Model download</text><line x1='390' y1='385' x2='425' y2='385' stroke='#0f766e' stroke-width='3'/><text x='434' y='389' font-family='Arial,sans-serif' font-size='11' fill='#52606d'>Update upload</text><circle cx='650' cy='385' r='6' fill='#dc2626'/><text x='662' y='389' font-family='Arial,sans-serif' font-size='11' fill='#52606d'>Disconnected</text><circle cx='780' cy='385' r='6' fill='#b45309'/><text x='792' y='389' font-family='Arial,sans-serif' font-size='11' fill='#52606d'>Delayed</text>")
    svg.append("</svg></div>")
    return "".join(svg)


def architecture_svg() -> str:
    """Responsive, deterministic eight-stage architecture illustration."""
    svg = ["<div class='cnn-architecture-card'><svg viewBox='0 0 1700 560' role='img' aria-label='Complete PneumoniaCNN architecture' xmlns='http://www.w3.org/2000/svg'>"]
    svg.append("<defs><marker id='cnn-arrow' markerWidth='10' markerHeight='10' refX='9' refY='4' orient='auto'><path d='M0,0 L10,4 L0,8 z' fill='#334e68'/></marker></defs><rect x='8' y='8' width='1684' height='544' rx='22' fill='#ffffff' stroke='#d9e2ec'/><text x='850' y='42' text-anchor='middle' font-family='Arial,sans-serif' font-size='23' font-weight='700' fill='#102a43'>PneumoniaCNN · 105,346 trainable parameters</text>")
    centres = [105, 315, 525, 735, 945, 1155, 1365, 1575]
    titles = ["Input", "Conv2d + ReLU", "MaxPool", "Conv2d + ReLU", "MaxPool", "Flatten", "Linear + ReLU", "Final Linear"]
    dimensions = ["1 × 28 × 28", "16 × 28 × 28", "16 × 14 × 14", "32 × 14 × 14", "32 × 7 × 7", "1,568 features", "64 features", "2 output logits"]
    details = ["Chest X-ray", "160 parameters", "0 parameters", "4,640 parameters", "0 parameters", "0 parameters", "100,416 parameters", "130 parameters"]

    # Input illustration.
    svg.append("<rect x='40' y='105' width='130' height='130' rx='14' fill='#3f4c5e'/><ellipse cx='105' cy='170' rx='44' ry='54' fill='none' stroke='#cbd5e1' stroke-width='5'/><path d='M105 118 L105 222 M66 152 Q105 184 144 152 M64 180 Q105 212 146 180 M68 207 Q105 233 142 207' fill='none' stroke='#cbd5e1' stroke-width='4'/>")
    # Feature-map stacks for the two convolutional stages and two pooling stages.
    def stack(cx: int, colour: str, stroke: str, scale: float = 1.0) -> None:
        width, height = int(112 * scale), int(130 * scale)
        left, top = cx - width // 2, 170 - height // 2
        for offset in (0, 10, 20, 30):
            svg.append(f"<rect x='{left + offset}' y='{top - offset}' width='{width}' height='{height}' rx='9' fill='{colour}' stroke='{stroke}' stroke-width='3'/>")

    stack(315, '#93c5fd', '#2563eb', 1.0)
    stack(525, '#bfdbfe', '#2563eb', .72)
    stack(735, '#5eead4', '#0f766e', 1.0)
    stack(945, '#99f6e4', '#0f766e', .72)
    # Flattened feature vector.
    svg.append("<rect x='1115' y='105' width='80' height='130' rx='10' fill='#c4b5fd' stroke='#7c3aed' stroke-width='3'/><path d='M1130 125h50 M1130 143h50 M1130 161h50 M1130 179h50 M1130 197h50 M1130 215h50' stroke='#5b21b6' stroke-width='5'/>")
    # Fully connected hidden layer and output logits.
    for y in (116, 143, 170, 197, 224):
        svg.append(f"<circle cx='1365' cy='{y}' r='10' fill='#8b5cf6'/>")
        for out_y in (150, 205):
            svg.append(f"<line x1='1377' y1='{y}' x2='1538' y2='{out_y}' stroke='#94a3b8' stroke-width='2'/>")
    svg.append("<circle cx='1550' cy='150' r='22' fill='#16a34a'/><circle cx='1550' cy='205' r='22' fill='#d97706'/><text x='1580' y='156' font-family='Arial,sans-serif' font-size='16' fill='#102a43'>Normal</text><text x='1580' y='211' font-family='Arial,sans-serif' font-size='16' fill='#102a43'>Pneumonia</text>")
    # Directional arrows between every stage.
    for start, end in zip(centres[:-1], centres[1:]):
        svg.append(f"<line x1='{start + 70}' y1='170' x2='{end - 70}' y2='170' stroke='#334e68' stroke-width='4' marker-end='url(#cnn-arrow)'/>")
    for centre, title, dimension, detail in zip(centres, titles, dimensions, details):
        svg.append(f"<text x='{centre}' y='300' text-anchor='middle' font-family='Arial,sans-serif' font-size='17' font-weight='700' fill='#102a43'>{title}</text><text x='{centre}' y='327' text-anchor='middle' font-family='Arial,sans-serif' font-size='14' fill='#334e68'>{dimension}</text><text x='{centre}' y='350' text-anchor='middle' font-family='Arial,sans-serif' font-size='12' fill='#52606d'>{detail}</text>")
    svg.append("<text x='850' y='420' text-anchor='middle' font-family='Arial,sans-serif' font-size='15' fill='#52606d'>Schematic feature-map stacks and neurons explain tensor flow; genuine measured activations are shown below.</text></svg></div>")
    return "".join(svg)


@st.cache_data(show_spinner=False)
def load_feature_maps(checkpoint_path: str) -> tuple | dict:
    """Load genuine validation-image activations when a compatible checkpoint exists."""
    try:
        import torch
        from src.data.pneumonia_mnist import load_pneumonia_mnist
        from src.models.cnn import PneumoniaCNN
        checkpoint = Path(checkpoint_path)
        if not checkpoint.exists():
            return None
        datasets = load_pneumonia_mnist(download=False)
        image, label = datasets["val"][0]
        model = PneumoniaCNN()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            conv1 = model.features[1](model.features[0](image.unsqueeze(0)))[0, :8].numpy()
            pooled = model.features[2](model.features[1](model.features[0](image.unsqueeze(0))))
            conv2 = model.features[4](model.features[3](pooled))[0, :8].numpy()
        label_value = int(label.reshape(-1)[0]) if hasattr(label, "reshape") else int(label)
        return image.numpy(), label_value, conv1, conv2
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def render_architecture_tab() -> None:
    st.subheader("The CNN used by the server and every client")
    st.caption("This is the actual 28×28 grayscale PneumoniaMNIST model. The diagram describes the model; feature maps below are shown only when a compatible saved checkpoint is available.")
    st.markdown(architecture_svg(), unsafe_allow_html=True)
    st.info("The model has 105,346 trainable parameters. Convolution and pooling layers extract progressively larger-scale patterns; the final two logits represent Normal and Pneumonia.")
    checkpoint_candidates = [str(path) for path in [CHECKPOINT_PATH, *(ROOT / "results" / "automated").glob("scenario_*/global_model_final.pt"), *(ROOT / "results" / "centralised").glob("*/model.pt")] if Path(path).exists()]
    if checkpoint_candidates:
        selected = st.selectbox("Saved model for genuine feature-map inspection", checkpoint_candidates, key="architecture_checkpoint")
        loaded = load_feature_maps(selected)
        if isinstance(loaded, tuple):
            image, label, conv1, conv2 = loaded
            st.write(f"Validation example label: **{label}** (0 = Normal, 1 = Pneumonia). These are genuine activations from the selected checkpoint; the architecture illustration above is schematic.")
            image_col, map_col = st.columns([1, 3])
            with image_col:
                st.image(image.squeeze(), clamp=True, caption="Actual validation image")
            with map_col:
                for title, activations in (("Conv1 + ReLU activations · 16 × 28 × 28", conv1), ("Conv2 + ReLU activations · 32 × 14 × 14", conv2)):
                    st.markdown(f"**{title}**")
                    map_figure = make_subplots(rows=2, cols=4, subplot_titles=[f"Filter {index + 1}" for index in range(8)])
                    for index, activation in enumerate(activations):
                        map_figure.add_trace(go.Heatmap(z=activation, colorscale="Viridis", showscale=False), row=index // 4 + 1, col=index % 4 + 1)
                    map_figure.update_layout(height=360, margin={"l": 10, "r": 10, "t": 35, "b": 10})
                    st.plotly_chart(map_figure, width="stretch")
        else:
            st.error(f"Checkpoint loading failed inside the dashboard: {loaded.get('error', 'unknown error')}")
    else:
        st.info("No saved checkpoint is available for feature-map inspection.")


def render_training_tab() -> None:
    runs = discover_runs()
    if not runs:
        st.info("No recorded runs are available yet.")
        return
    labels = [run["label"] for run in runs]
    selected_label = st.selectbox("Recorded run", labels, key="analysis_run")
    run = runs[labels.index(selected_label)]
    if run["kind"] == "centralised":
        metrics = run["metrics"]
        history = pd.DataFrame(metrics.get("history", []))
        st.caption("Centralised training history. Validation metrics are not test metrics.")
        if not history.empty:
            figure = go.Figure()
            if "training_loss" in history: figure.add_trace(go.Scatter(x=history["epoch"], y=history["training_loss"], name="Local/central training loss"))
            if "validation" in history:
                figure.add_trace(go.Scatter(x=history["epoch"], y=[item.get("loss") for item in history["validation"]], name="Validation loss"))
                figure.add_trace(go.Scatter(x=history["epoch"], y=[item.get("accuracy") for item in history["validation"]], name="Validation accuracy", yaxis="y2"))
            figure.update_layout(height=360, xaxis_title="Epoch", yaxis_title="Loss", yaxis2={"title": "Accuracy", "overlaying": "y", "side": "right", "tickformat": ".0%"})
            st.plotly_chart(figure, width="stretch")
        st.json(metrics.get("test_metrics", {}))
        return
    events = _run_events(run)
    accepted = events[events["event"] == "update_accepted"].copy() if not events.empty and "event" in events else pd.DataFrame()
    if accepted.empty:
        st.info("This run has no accepted-update records.")
        return
    st.caption("Local training loss and global validation metrics are shown separately. Each row is an independently accepted asynchronous update.")
    figure = go.Figure()
    x = accepted.get("server_version_after", pd.Series(range(1, len(accepted) + 1)))
    if "train_loss" in accepted:
        for client_id, client_rows in accepted.groupby("client_id", dropna=False):
            figure.add_trace(go.Scatter(x=client_rows.get("server_version_after", client_rows.index), y=client_rows["train_loss"], name=f"{client_id} local loss", mode="lines+markers", line={"color": CLIENT_COLORS.get(str(client_id), "#64748b")}))
    if "validation_loss" in accepted: figure.add_trace(go.Scatter(x=x, y=accepted["validation_loss"], name="Global validation loss", mode="lines+markers"))
    if "validation_accuracy" in accepted: figure.add_trace(go.Scatter(x=x, y=accepted["validation_accuracy"], name="Global validation accuracy", mode="lines+markers", yaxis="y2"))
    figure.update_layout(height=360, xaxis_title="Global model version after update", yaxis_title="Loss", yaxis2={"title": "Accuracy", "overlaying": "y", "side": "right", "tickformat": ".0%"})
    st.plotly_chart(figure, width="stretch")
    quality = go.Figure()
    for field, label in [("validation_accuracy", "Accuracy"), ("validation_f1", "F1"), ("validation_roc_auc", "ROC-AUC"), ("validation_pr_auc", "PR-AUC")]:
        if field in accepted:
            quality.add_trace(go.Scatter(x=x, y=accepted[field], name=label, mode="lines+markers"))
    if quality.data:
        quality.update_layout(height=300, title="Global validation quality metrics", xaxis_title="Global model version after update", yaxis_title="Score", yaxis={"range": [0, 1], "tickformat": ".0%"}, legend={"orientation": "h", "y": -0.25})
        st.plotly_chart(quality, width="stretch")
    diagnostic_left, diagnostic_right = st.columns(2)
    with diagnostic_left:
        staleness_figure = go.Figure()
        if "staleness" in accepted:
            staleness_figure.add_trace(go.Scatter(x=x, y=accepted["staleness"], name="Staleness", mode="lines+markers", line={"color": "#d97706"}))
        staleness_figure.update_layout(height=250, title="Version staleness", xaxis_title="Global version", yaxis_title="Versions", margin={"t": 50, "b": 45})
        st.plotly_chart(staleness_figure, width="stretch")
    with diagnostic_right:
        weight_figure = go.Figure()
        if "aggregation_weight" in accepted:
            weight_figure.add_trace(go.Scatter(x=x, y=accepted["aggregation_weight"], name="Aggregation weight", mode="lines+markers", line={"color": "#0f766e"}))
        weight_figure.update_layout(height=250, title="Interpolation weight", xaxis_title="Global version", yaxis_title="Weight", yaxis={"range": [0, 1]}, margin={"t": 50, "b": 45})
        st.plotly_chart(weight_figure, width="stretch")
    columns = ["client_id", "update_id", "train_loss", "client_base_version", "server_version_before", "server_version_after", "staleness", "aggregation_weight", "computation_seconds", "validation_accuracy", "validation_loss", "validation_f1", "validation_roc_auc", "validation_pr_auc"]
    available = [column for column in columns if column in accepted]
    st.dataframe(accepted[available].rename(columns={"client_id": "Client", "update_id": "Update ID", "train_loss": "Local training loss", "client_base_version": "Base model version", "server_version_before": "Global version before", "server_version_after": "Global version after", "staleness": "Staleness", "aggregation_weight": "Aggregation weight", "computation_seconds": "Computation duration (s)", "validation_accuracy": "Global validation accuracy", "validation_loss": "Global validation loss", "validation_f1": "Global validation F1", "validation_roc_auc": "Global validation ROC-AUC", "validation_pr_auc": "Global validation PR-AUC"}), width="stretch", hide_index=True)
    update_ids = accepted["update_id"].astype(str).tolist() if "update_id" in accepted else []
    if update_ids:
        selected_update = st.selectbox("Explain an accepted update", update_ids, key="selected_update")
        selected_row = accepted[accepted["update_id"].astype(str) == selected_update].iloc[-1]
        before = selected_row.get("server_version_before")
        base = selected_row.get("client_base_version")
        st.info(
            f"{selected_update} was produced by {selected_row.get('client_id', 'the client')}. "
            f"Staleness is the version difference: server v{int(before)} − client base v{int(base)} = "
            f"{int(selected_row.get('staleness', 0))}. The recorded interpolation weight was "
            f"{float(selected_row.get('aggregation_weight', 0)):.3f}; it decreases as staleness increases."
        )


def render_results_tab() -> None:
    """Present the verified experimental evaluation without re-running analysis logic."""
    summary_path = FORMAL_ANALYSIS_DIR / "scenario_test_summary_mean_sd.csv"
    runs_path = FORMAL_ANALYSIS_DIR / "individual_run_summary.csv"
    if not summary_path.exists() or not runs_path.exists():
        st.warning("Experimental analysis outputs are not available. Run the isolated analysis command before opening this page.")
        return

    summary = pd.read_csv(summary_path)
    runs = pd.read_csv(runs_path)
    central = pd.read_csv(FORMAL_ANALYSIS_DIR / "centralised_reference_summary.csv") if (FORMAL_ANALYSIS_DIR / "centralised_reference_summary.csv").exists() else pd.DataFrame()
    equal_updates = pd.read_csv(FORMAL_ANALYSIS_DIR / "equal_update_comparisons.csv") if (FORMAL_ANALYSIS_DIR / "equal_update_comparisons.csv").exists() else pd.DataFrame()
    equal_time = pd.read_csv(FORMAL_ANALYSIS_DIR / "equal_time_comparisons.csv") if (FORMAL_ANALYSIS_DIR / "equal_time_comparisons.csv").exists() else pd.DataFrame()

    st.caption("Experimental evaluation and analysis · 12 asynchronous Flower runs · descriptive results only (n=3 repetitions per scenario)")
    metric_cols = st.columns(4)
    metric_cols[0].metric("Experimental runs", len(runs))
    metric_cols[1].metric("Scenarios", summary["scenario"].nunique())
    metric_cols[2].metric("Accepted updates / run", int(runs["accepted_updates"].iloc[0]))
    metric_cols[3].metric("Per-client cap", 10)

    with st.expander("Approved experimental configuration and scope", expanded=True):
        st.markdown("**Seeds:** model/training seeds 2026, 2027, 2028 · **partition seed:** 2026 · **clients:** 3 · **local training:** 1 epoch, batch size 32, Adam, learning rate 0.001, CPU · **aggregation:** α = 0.5 · **stopping:** 30 accepted updates, maximum 10 per client, 60-second limit.")
        configuration = pd.DataFrame([
            {"Scenario": "A", "Condition": "Fixed application-level delay", "Connectivity": "No disconnections", "Profile": "0.2 s baseline"},
            {"Scenario": "B", "Condition": "Variable application-level delay", "Connectivity": "No disconnections", "Profile": "Seeded values: 0.1, 0.2, 0.5, 1.0 s"},
            {"Scenario": "C", "Condition": "Fixed application-level delay", "Connectivity": "client_1 disconnected [0.8, 4.0) and [8.0, 11.0)", "Profile": "0.2 s baseline"},
            {"Scenario": "D", "Condition": "Variable application-level delay", "Connectivity": "client_1 disconnected [0.8, 4.0) and [8.0, 11.0)", "Profile": "Same seeded mechanism as B"},
        ])
        st.dataframe(configuration, width="stretch", hide_index=True)
        st.caption("Comparisons exclude manual demonstrations and validation-only pilots. The injected delays are application-level simulation inputs, not physical network measurements.")

    scenario_labels = {
        "A": "A · Normal connectivity",
        "B": "B · Variable delays",
        "C": "C · Disconnection / reconnection",
        "D": "D · Delays + disconnection",
    }
    scenario_colours = {"Centralised Reference": "#102a43", "A": "#2563eb", "B": "#0f766e", "C": "#b45309", "D": "#dc2626"}
    metric_labels = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1-score", "roc_auc": "ROC-AUC", "pr_auc": "Average Precision (AP)", "loss": "Loss"}
    overview_tab, performance_tab, convergence_tab, async_tab, evidence_tab = st.tabs(["Experiment overview", "Predictive performance", "Convergence", "Asynchronous behaviour", "Evidence and limitations"])
    with overview_tab:
        st.subheader("Scenario-level held-out test results")
        overview = summary[["scenario", "n", "accuracy_mean", "accuracy_sd", "loss_mean", "loss_sd", "f1_mean", "f1_sd", "roc_auc_mean", "roc_auc_sd", "pr_auc_mean", "pr_auc_sd"]].copy()
        overview.columns = ["Scenario", "Repetitions", "Accuracy mean", "Accuracy SD", "Loss mean", "Loss SD", "F1-score mean", "F1-score SD", "ROC-AUC mean", "ROC-AUC SD", "Average Precision (AP) mean", "Average Precision (AP) SD"]
        st.dataframe(overview.style.format({column: "{:.4f}" for column in overview.columns if column not in {"Scenario", "Repetitions"}}), width="stretch", hide_index=True)
        st.caption("AP is sklearn average_precision_score, reported as Average Precision rather than trapezoidal PR-curve integration. Means use sample standard deviation across the three seeds.")
        if not central.empty:
            comparison = pd.DataFrame({
                "System": ["Centralised Reference", "A · Normal connectivity", "B · Variable delays", "C · Disconnection / reconnection", "D · Delays + disconnection"],
                "Accuracy": [central["accuracy"].mean(), *summary["accuracy_mean"].tolist()],
                "SD": [central["accuracy"].std(ddof=1), *summary["accuracy_sd"].tolist()],
            })
            comparison["Label"] = comparison.apply(lambda row: f"{row['Accuracy']:.2%} ± {row['SD']:.2%}", axis=1)
            label_padding = 0.015
            annotations = [
                {
                    "x": float(row["Accuracy"] + row["SD"] + label_padding),
                    "y": row["System"],
                    "xref": "x",
                    "yref": "y",
                    "text": row["Label"],
                    "showarrow": False,
                    "xanchor": "left",
                    "yanchor": "middle",
                    "font": {"size": 13, "color": "#102a43"},
                }
                for _, row in comparison.iterrows()
            ]
            fig = go.Figure(go.Bar(
                x=comparison["Accuracy"],
                y=comparison["System"],
                orientation="h",
                error_x={"type": "data", "array": comparison["SD"], "visible": True},
                cliponaxis=False,
                marker_color=["#102a43", "#2563eb", "#0f766e", "#b45309", "#dc2626"],
                hovertemplate="%{y}<br>Mean accuracy: %{x:.2%}<br>Sample SD: %{customdata:.2%}<extra></extra>",
                customdata=comparison["SD"],
            ))
            fig.update_layout(height=420, title="Held-out test accuracy: centralised reference versus implemented asynchronous FL", xaxis={"title": "Accuracy", "range": [0, 1], "tickformat": ".0%"}, yaxis={"title": None, "categoryorder": "array", "categoryarray": comparison["System"].tolist()[::-1]}, annotations=annotations, margin={"t": 65, "r": 145, "l": 195, "b": 45})
            st.plotly_chart(fig, width="stretch")
            st.caption("The centralised reference is predictive context, not a synchronous federated-learning comparison. Both use held-out test metrics from the saved evidence.")

    with performance_tab:
        st.subheader("Held-out test predictive performance")
        metric = st.selectbox("Metric", list(metric_labels), format_func=lambda value: metric_labels[value], key="formal_metric")
        comparison = pd.DataFrame({
            "System": ["Centralised Reference", *summary["scenario"].tolist()],
            "Label": ["Centralised Reference", *[scenario_labels.get(value, value) for value in summary["scenario"]]],
            "Mean": [central[metric].mean() if not central.empty and metric in central else float("nan"), *summary[f"{metric}_mean"].tolist()],
            "SD": [central[metric].std(ddof=1) if not central.empty and metric in central else float("nan"), *summary[f"{metric}_sd"].tolist()],
        })
        comparison = comparison.dropna(subset=["Mean"]).reset_index(drop=True)
        is_loss = metric == "loss"
        metric_title = metric_labels[metric]
        comparison["Value label"] = comparison.apply(
            lambda row: f"{row['Mean']:.3f} ± {row['SD']:.3f}" if is_loss else f"{row['Mean']:.2%} ± {row['SD']:.2%}",
            axis=1,
        )
        padding = 0.04 if is_loss else 0.015
        annotations = [
            {
                "x": float(row["Mean"] + row["SD"] + padding),
                "y": row["Label"],
                "xref": "x",
                "yref": "y",
                "text": row["Value label"],
                "showarrow": False,
                "xanchor": "left",
                "yanchor": "middle",
                "font": {"size": 13, "color": "#102a43"},
            }
            for _, row in comparison.iterrows()
        ]
        chart = go.Figure(go.Bar(
            x=comparison["Mean"],
            y=comparison["Label"],
            orientation="h",
            error_x={"type": "data", "array": comparison["SD"], "visible": True},
            cliponaxis=False,
            marker_color=[scenario_colours.get(system, "#52606d") for system in comparison["System"]],
            customdata=comparison[["SD", "System"]],
            hovertemplate="%{y}<br>Mean: %{x:.2%}<br>Sample SD: %{customdata[0]:.2%}<extra></extra>" if not is_loss else "%{y}<br>Mean: %{x:.3f}<br>Sample SD: %{customdata[0]:.3f}<extra></extra>",
        ))
        x_max = 1.0 if not is_loss else max(0.1, float((comparison["Mean"] + comparison["SD"]).max() + padding) * 1.12)
        chart.update_layout(
            height=420,
            title=f"Held-out test {metric_title}: mean ± sample SD",
            xaxis={"title": "Held-out test loss" if is_loss else "Held-out test metric", "range": [0, x_max], "tickformat": ".0%" if not is_loss else ".2f"},
            yaxis={"title": None, "categoryorder": "array", "categoryarray": comparison["Label"].tolist()[::-1]},
            annotations=annotations,
            margin={"t": 65, "r": 170, "l": 205, "b": 45},
            showlegend=False,
        )
        st.plotly_chart(chart, width="stretch")
        st.caption("Held-out test results from the saved experimental evaluation. Bars show the mean across three seeds; error bars and labels show sample standard deviation. The centralised reference is predictive context, not a synchronous federated-learning comparison.")
        validation = runs.groupby("scenario").agg(validation_accuracy_mean=("final_validation_accuracy", "mean"), validation_accuracy_sd=("final_validation_accuracy", "std"), validation_loss_mean=("final_validation_loss", "mean"), validation_loss_sd=("final_validation_loss", "std")).reset_index()
        validation.columns = ["Scenario", "Validation accuracy mean", "Validation accuracy SD", "Validation loss mean", "Validation loss SD"]
        st.markdown("**Final global validation metrics**")
        st.dataframe(validation.style.format({column: "{:.4f}" for column in validation.columns if column != "Scenario"}), width="stretch", hide_index=True)
        st.caption("Validation metrics are recorded after the final accepted update. Held-out test metrics are evaluated once at the predefined final run state.")

    with convergence_tab:
        st.subheader("Convergence and fair comparison points")
        convergence_image = FORMAL_ANALYSIS_DIR / "figures" / "validation_convergence.png"
        if convergence_image.exists():
            st.image(str(convergence_image), caption="Individual recorded validation traces by accepted global update · Scenario A seed 2026, B seed 2026, C seed 2026, D seed 2026. These are not three-seed averaged curves; scenario-level summary statistics use all three seeds.")
        if not equal_updates.empty:
            update_summary = equal_updates[equal_updates["eligible"]].groupby(["scenario", "accepted_update_point"]).agg(repetitions=("run_id", "count"), validation_accuracy_mean=("validation_accuracy", "mean"), validation_accuracy_sd=("validation_accuracy", "std"), validation_loss_mean=("validation_loss", "mean"), validation_loss_sd=("validation_loss", "std")).reset_index()
            update_summary.columns = ["Scenario", "Accepted updates", "Eligible repetitions", "Validation accuracy mean", "Validation accuracy SD", "Validation loss mean", "Validation loss SD"]
            st.markdown("**Equal accepted-update comparisons**")
            st.dataframe(update_summary.style.format({column: "{:.4f}" for column in update_summary.columns if column not in {"Scenario", "Accepted updates", "Eligible repetitions"}}), width="stretch", hide_index=True)
        if not equal_time.empty:
            time_summary = equal_time[equal_time["strict_active_observation"]].groupby(["scenario", "time_point_seconds"]).agg(repetitions=("run_id", "count"), validation_accuracy_mean=("validation_accuracy", "mean"), validation_accuracy_sd=("validation_accuracy", "std"), validation_loss_mean=("validation_loss", "mean"), validation_loss_sd=("validation_loss", "std")).reset_index()
            time_summary.columns = ["Scenario", "Elapsed point (s)", "Eligible repetitions", "Validation accuracy mean", "Validation accuracy SD", "Validation loss mean", "Validation loss SD"]
            st.markdown("**Strict equal elapsed-time comparisons**")
            st.dataframe(time_summary.style.format({column: "{:.4f}" for column in time_summary.columns if column not in {"Scenario", "Elapsed point (s)", "Eligible repetitions"}}), width="stretch", hide_index=True)
            time_plot = go.Figure()
            time_labels = {10.0: "10 seconds", 15.0: "15 seconds"}
            for scenario, values in time_summary.groupby("Scenario", sort=False):
                values = values.sort_values("Elapsed point (s)")
                time_plot.add_trace(go.Bar(
                    x=[time_labels.get(float(point), f"{point:g} seconds") for point in values["Elapsed point (s)"]],
                    y=values["Validation accuracy mean"],
                    error_y={"type": "data", "array": values["Validation accuracy SD"], "visible": True},
                    name=scenario_labels.get(scenario, scenario),
                    marker_color=scenario_colours.get(scenario, "#52606d"),
                    text=[f"{mean:.2%} ± {sd:.2%}" for mean, sd in zip(values["Validation accuracy mean"], values["Validation accuracy SD"])],
                    textposition="outside",
                    textfont={"size": 11, "color": "#102a43"},
                    cliponaxis=False,
                    customdata=values[["Eligible repetitions", "Validation accuracy SD"]],
                    hovertemplate="%{fullData.name}<br>%{x}<br>Mean validation accuracy: %{y:.2%}<br>Sample SD: %{customdata[1]:.2%}<br>Eligible repetitions: %{customdata[0]}<extra></extra>",
                ))
            time_plot.update_layout(height=390, barmode="group", bargap=0.24, bargroupgap=0.08, title="Validation accuracy at strict observed elapsed times", xaxis_title="Elapsed experiment time", yaxis={"title": "Global validation accuracy", "range": [0, 1], "tickformat": ".0%"}, legend_title="Scenario", margin={"t": 80, "b": 80})
            st.plotly_chart(time_plot, width="stretch")
            st.caption("Grouped bars use the verified three-seed means and sample SDs at 10 and 15 seconds. Each value is the most recent recorded accepted-update state at or before the time point; no interpolation or post-completion carry-forward is used.")

    with async_tab:
        st.subheader("Staleness, participation and recovery")
        accepted_records = []
        for run_dir in sorted(FORMAL_ROOT.glob("scenario_*/events.jsonl")):
            events = _event_file(run_dir)
            if not events.empty and "event" in events:
                accepted_records.append(events[events["event"] == "update_accepted"].assign(scenario=run_dir.parent.name.split("_")[1]))
        accepted_records = pd.concat(accepted_records, ignore_index=True) if accepted_records else pd.DataFrame()
        left, right = st.columns(2)
        if not accepted_records.empty:
            with left:
                fig = go.Figure()
                for scenario, values in accepted_records.groupby("scenario"):
                    colour = scenario_colours.get(scenario, "#52606d")
                    fig.add_trace(go.Box(y=values["staleness"], name=scenario_labels.get(scenario, scenario), boxmean=True, marker_color=colour, line_color=colour))
                fig.update_layout(height=300, title="Recorded update staleness", yaxis_title="Version-based staleness", showlegend=False)
                st.plotly_chart(fig, width="stretch")
            with right:
                fig = go.Figure()
                for scenario, values in accepted_records.groupby("scenario"):
                    colour = scenario_colours.get(scenario, "#52606d")
                    fig.add_trace(go.Box(y=values["aggregation_weight"], name=scenario_labels.get(scenario, scenario), boxmean=True, marker_color=colour, line_color=colour))
                fig.update_layout(height=300, title="Recorded aggregation weights", yaxis={"title": "Weight", "range": [0, 1]}, showlegend=False)
                st.plotly_chart(fig, width="stretch")
        participation_cols = ["scenario", "seed", "accepted_client_0", "accepted_client_1", "accepted_client_2", "recovery_count", "recovery_latency_mean_seconds"]
        participation = runs[[column for column in participation_cols if column in runs]].copy()
        st.markdown("**Per-run participation and recovery records**")
        st.dataframe(participation, width="stretch", hide_index=True)
        st.caption("Balanced final participation is imposed by the 10-update client cap and is not, by itself, evidence of algorithmic fairness. Recovery counts resumed participation; they do not imply recovery of predictive performance.")
        efficiency_cols = ["scenario", "seed", "elapsed_seconds", "completed_training_jobs", "training_sample_exposure_estimate", "accepted_updates_per_second", "mean_computation_seconds", "estimated_communication_bytes", "delay_total_injected_seconds"]
        st.markdown("**Measured and estimated efficiency quantities**")
        st.dataframe(runs[[column for column in efficiency_cols if column in runs]], width="stretch", hide_index=True)
        st.caption("Elapsed time and computation duration are recorded runtime quantities. Delay totals are injected application-level values. Communication bytes are estimated model tensor payloads and exclude protocol/transport overhead and physical network traffic.")

    with evidence_tab:
        st.subheader("Key experimental findings")
        accuracy_order = summary.sort_values("accuracy_mean", ascending=False)
        best_accuracy = accuracy_order.iloc[0]
        lowest_accuracy = accuracy_order.iloc[-1]
        central_accuracy = float(central["accuracy"].mean()) if not central.empty and "accuracy" in central else float("nan")
        st.markdown(
            f"**Predictive performance.** Scenario {best_accuracy['scenario']} achieved the highest mean held-out accuracy "
            f"({best_accuracy['accuracy_mean']:.2%} ± {best_accuracy['accuracy_sd']:.2%}); Scenario {lowest_accuracy['scenario']} was lowest "
            f"({lowest_accuracy['accuracy_mean']:.2%} ± {lowest_accuracy['accuracy_sd']:.2%}). The centralised reference was "
            f"{central_accuracy:.2%} on average across its three seeds. This is predictive context for the implemented asynchronous system, "
            "not a synchronous federated-learning comparison."
        )
        scenario_summary = summary.set_index("scenario")
        if {"C", "D"}.issubset(scenario_summary.index):
            st.markdown(
                f"**Connectivity effects.** The combined condition D did not simply worsen every outcome relative to C: its mean held-out "
                f"accuracy was {scenario_summary.loc['D', 'accuracy_mean']:.2%}, compared with {scenario_summary.loc['C', 'accuracy_mean']:.2%} for C, "
                f"while its mean elapsed time was {scenario_summary.loc['D', 'elapsed_seconds_mean']:.1f}s versus {scenario_summary.loc['C', 'elapsed_seconds_mean']:.1f}s. "
                "This non-monotonic result is retained as an observed finding rather than treated as a guaranteed connectivity penalty."
            )
        st.markdown(
            f"**Asynchronous behaviour.** Mean version-based staleness across scenarios was {summary['mean_staleness_mean'].mean():.2f}; "
            f"the highest scenario mean was {summary['mean_staleness_mean'].max():.2f}. Recovery records describe resumed participation after reconnection, "
            "not recovery of predictive performance."
        )
        fastest = summary.sort_values("elapsed_seconds_mean").iloc[0]
        slowest = summary.sort_values("elapsed_seconds_mean").iloc[-1]
        st.markdown(
            f"**Efficiency.** Mean observed elapsed time ranged from {fastest['elapsed_seconds_mean']:.1f}s in scenario {fastest['scenario']} "
            f"to {slowest['elapsed_seconds_mean']:.1f}s in scenario {slowest['scenario']}. Injected communication delays are simulated inputs; "
            "estimated model-payload bytes are not measurements of physical network traffic."
        )

        st.subheader("Interpretation and research limitations")
        st.markdown(
            "The results demonstrate how independently arriving updates, version staleness and simulated connectivity conditions affect an "
            "asynchronous Flower workflow under the tested configuration. They do not establish clinical suitability, patient-level independence, "
            "guaranteed privacy, algorithmic fairness or real-world network performance. Results are descriptive because each scenario has three repetitions. "
            "The official PneumoniaMNIST splits were preserved despite documented exact-image duplicates, so generalisation should be interpreted as "
            "performance on the official splits rather than strict image-unique generalisation."
        )
        with st.expander("Reproducibility and supporting evidence"):
            st.markdown(
                "The experimental evaluation used model/training seeds 2026, 2027 and 2028, partition seed 2026, three clients, one local epoch, "
                "batch size 32, Adam at learning rate 0.001, CPU execution, α = 0.5, 30 accepted updates with a 10-update client cap, and a 60-second limit. "
                "Validation metrics were recorded after accepted updates; held-out test metrics were evaluated once at the final run state."
            )
            st.code("results/formal_stage3_seeded/\nresults/formal_stage4_analysis/\nresults/centralised/")
            st.caption("Original JSONL events, manifests, checkpoints, CSV summaries, figures and the reproducibility manifest remain in these directories.")
        with st.expander("Technical definitions and dataset duplicate disclosure"):
            st.markdown(
                "Staleness is `server_version_before − client_base_version`; aggregation weight is `0.5 / (1 + staleness)`. "
                "Recovery latency is measured from reconnection to the first accepted resumed update, and recovery episodes are counted from recorded recovery events. "
                "Computation duration is client-reported local training time; elapsed duration is observed run time. Communication volume is an estimated tensor-payload size and excludes protocol, transport and physical-network overhead. "
                "Equal-time comparisons use the most recent genuinely observed accepted-update state at or before the requested time; no interpolation or post-completion carry-forward is used. "
                "The exact-image audit reported 18 duplicate images within training, 3 within test, 8 training/validation matches, and no training/test or validation/test matches. "
                "These duplicates were reported but not removed, and the audit establishes pixel identity rather than label leakage."
            )
        with st.expander("Generated analysis document"):
            findings_path = FORMAL_ANALYSIS_DIR / "findings_and_limitations.md"
            if findings_path.exists():
                findings_text = findings_path.read_text(encoding="utf-8")
                findings_text = findings_text.replace("Formal Stage 4", "Experimental analysis").replace("Stage 3", "experimental evaluation").replace("Stage 4", "experimental analysis")
                st.markdown(findings_text)
            else:
                st.info("The generated findings document is unavailable.")


def render_experiment_controls() -> None:
    """Render controls only inside Experiment Lab, never on the replay page."""
    active = process_running() or read_status().get("status") in {"starting", "running"}
    st.subheader("Experiment controls")
    st.caption("These controls launch the genuine Flower experiment. The Demonstration section is recorded playback only.")
    control_row = st.columns(5)
    with control_row[0]:
        refresh_seconds = st.slider("Refresh (s)", 1, 10, 2, key="experiment_refresh_seconds")
    with control_row[1]:
        max_updates = st.slider("Updates per client", 1, 20, 5, disabled=active, key="experiment_max_updates")
    with control_row[2]:
        duration = st.slider("Time budget (s)", 30, 900, 300, step=30, disabled=active, key="experiment_duration")
    with control_row[3]:
        local_epochs = st.slider("Local epochs", 1, 5, 1, disabled=active, key="experiment_local_epochs")
    with control_row[4]:
        communication_delay = st.slider("Baseline delay (s)", 0.0, 5.0, 0.0, step=0.5, disabled=active, key="experiment_communication_delay")
    action_row = st.columns(3)
    with action_row[0]:
        if st.button("Start Flower experiment", type="primary", disabled=active, use_container_width=True):
            if start_demo(max_updates, duration, local_epochs, communication_delay):
                st.success("Flower experiment started in a separate process.")
                st.rerun()
            else:
                st.warning("An experiment is already running.")
    with action_row[1]:
        if st.button("Stop experiment", disabled=not active, use_container_width=True):
            stop_demo()
            st.warning("Flower experiment stop requested.")
    with action_row[2]:
        if st.button("Reset connectivity controls", use_container_width=True):
            write_control({client_id: "connected" for client_id in CLIENT_IDS})
            if not active:
                archive_previous_live_run()
                clear_current_live_state()
                st.success("Connectivity controls reset and the displayed run was archived.")
            else:
                st.success("Connectivity controls reset; accumulated experiment results were retained.")
    st.info("Connectivity controls are application-level simulation inputs. Computation already in progress is retained; completed replies are buffered until reconnection.")


DEMO_SCENARIOS = {
    "A": "Normal asynchronous operation with fixed baseline communication delay.",
    "B": "Variable communication delays without client disconnections.",
    "C": "Temporary client disconnection followed by reconnection with fixed delay.",
    "D": "Combined variable communication delays and temporary disconnection.",
}


def _recorded_demo_runs() -> dict[str, dict]:
    """Return only complete automated scenario runs, grouped by scenario label."""
    selected: dict[str, dict] = {}
    for run in discover_runs():
        if run.get("kind") != "automated":
            continue
        scenario = str(run.get("scenario", {}).get("scenario") or run.get("manifest", {}).get("scenario") or "")
        if scenario not in DEMO_SCENARIOS or scenario in selected:
            continue
        events = _run_events(run)
        status = str(run.get("manifest", {}).get("status", ""))
        complete_event = not events.empty and "event" in events and "experiment_completed" in set(events["event"])
        if status.lower() in {"completed", "complete"} or complete_event:
            selected[scenario] = run
    return selected


def _demo_position_for_time(events: pd.DataFrame, recorded_time: float) -> int:
    if events.empty or "elapsed_seconds" not in events:
        return 0
    elapsed = pd.to_numeric(events["elapsed_seconds"], errors="coerce").fillna(0.0)
    return int((elapsed <= recorded_time).sum())


def render_demonstration() -> None:
    """Present recorded Flower outcomes without starting any execution process."""
    st.subheader("Recorded asynchronous demonstration")
    st.caption("Playback only · reads saved JSONL event records · never launches Flower, Ray, training or network activity.")
    runs = _recorded_demo_runs()
    selector_col, speed_col = st.columns([3, 1])
    with selector_col:
        scenario = st.selectbox("Demonstration scenario", list(DEMO_SCENARIOS), format_func=lambda value: f"{value} · {DEMO_SCENARIOS[value]}", key="demo_scenario")
    with speed_col:
        speed = st.select_slider("Playback speed", options=[0.25, 0.5, 1.0, 2.0, 4.0], value=st.session_state.get("demo_speed", 1.0), format_func=lambda value: f"{value:g}×", key="demo_speed")
    if st.session_state.get("demo_loaded_scenario") != scenario:
        st.session_state.demo_loaded_scenario = scenario
        st.session_state.demo_position = 0
        st.session_state.demo_playing = False
        st.session_state.demo_wall_start = None

    run = runs.get(scenario)
    if run is None:
        st.warning(f"No complete recorded automated run is available for scenario {scenario}. This scenario is not substituted with another trace.")
        return
    events = _run_events(run)
    if events.empty:
        st.warning(f"The selected scenario {scenario} has no readable event records.")
        return
    total = len(events)
    position = int(min(max(st.session_state.get("demo_position", 0), 0), total))
    controls = st.columns(5)
    with controls[0]:
        if st.button("▶ Play" if not st.session_state.get("demo_playing", False) else "Ⅱ Pause", key="demo_play_pause", use_container_width=True):
            if st.session_state.get("demo_playing", False):
                st.session_state.demo_playing = False
            elif position < total:
                elapsed = pd.to_numeric(events["elapsed_seconds"], errors="coerce").fillna(0.0)
                st.session_state.demo_recorded_start = float(elapsed.iloc[position - 1]) if position else float(elapsed.iloc[0])
                st.session_state.demo_wall_start = time.monotonic()
                st.session_state.demo_playing = True
            st.rerun()
    with controls[1]:
        if st.button("↺ Restart", key="demo_restart", use_container_width=True):
            st.session_state.demo_position = 0
            st.session_state.demo_playing = False
            st.rerun()
    with controls[2]:
        if st.button("← Previous", key="demo_previous", disabled=position <= 0, use_container_width=True):
            st.session_state.demo_position = max(0, position - 1)
            st.session_state.demo_playing = False
            st.rerun()
    with controls[3]:
        if st.button("Next →", key="demo_next", disabled=position >= total, use_container_width=True):
            st.session_state.demo_position = min(total, position + 1)
            st.session_state.demo_playing = False
            st.rerun()
    with controls[4]:
        st.metric("Recorded events", total)
    @st.fragment(run_every=0.5)
    def render_demo_frame() -> None:
        """Refresh the playback frame without rerunning the rest of the dashboard."""
        current = int(st.session_state.get("demo_position", 0))
        slider_position = st.slider("Recorded event position", 0, total, current)
        if slider_position != current:
            st.session_state.demo_position = slider_position
            st.session_state.demo_playing = False
            current = slider_position
        if st.session_state.get("demo_playing", False):
            if current >= total:
                st.session_state.demo_playing = False
            else:
                elapsed = pd.to_numeric(events["elapsed_seconds"], errors="coerce").fillna(0.0)
                start_recorded = float(st.session_state.get("demo_recorded_start", elapsed.iloc[0]))
                start_wall = float(st.session_state.get("demo_wall_start", time.monotonic()))
                target = start_recorded + (time.monotonic() - start_wall) * float(st.session_state.get("demo_speed", speed))
                next_position = _demo_position_for_time(events, target)
                if next_position <= current:
                    next_position = min(total, current + 1)
                st.session_state.demo_position = next_position
                if next_position >= total:
                    st.session_state.demo_playing = False
                current = next_position
        shown = events.iloc[:current]
        accepted = shown[shown["event"] == "update_accepted"] if "event" in shown else pd.DataFrame()
        version = int(pd.to_numeric(accepted.get("server_version_after", pd.Series(dtype=float)), errors="coerce").max()) if not accepted.empty else 0
        elapsed_value = float(pd.to_numeric(shown.get("elapsed_seconds", pd.Series(dtype=float)), errors="coerce").max()) if not shown.empty else 0.0
        latest_accuracy = _last_metric(shown, "update_accepted", "validation_accuracy")
        metric_cols = st.columns(4)
        metric_cols[0].metric("Global model version", f"v{version}")
        metric_cols[1].metric("Recorded elapsed time", f"{elapsed_value:.1f}s")
        metric_cols[2].metric("Accepted updates", len(accepted))
        metric_cols[3].metric("Latest validation accuracy", f"{float(latest_accuracy):.1%}" if _present(latest_accuracy) else "—")
        st.caption(f"Source: {run['label']} · playback time is independent of recorded experiment time · {'Playing' if st.session_state.get('demo_playing') else 'Paused'}")
        st.markdown(workflow_svg(shown, _control_at(shown), 10, run_active=False), unsafe_allow_html=True)
        if current:
            latest = shown.iloc[-1]
            event_name = str(latest.get("event", "event")).replace("_", " ").title()
            st.info(f"Latest recorded event · {event_name} · {_event_details(latest)}")
        st.caption("The diagram reconstructs state from events up to the selected position. It does not display future activity as ongoing.")
    render_demo_frame()


refresh_seconds = int(st.session_state.get("experiment_refresh_seconds", 2))


@st.fragment(run_every=refresh_seconds)
def live_monitor() -> None:
    running = process_running()
    status_payload = read_status()
    active = running or status_payload.get("status") in {"starting", "running"}
    # Keep completed, cancelled and failed runs visible until an explicit
    # reset or a new successful launch archives the current display.
    events = read_events()
    control = read_control()
    max_updates = int(st.session_state.get("experiment_max_updates", 5))
    states = derive_states(events, control, max_updates)

    st.subheader("Live asynchronous workflow")
    st.caption("The server accepts each valid update independently. Arrows and highlighted activity are based on recorded Flower/application events; they are not an animation of unmeasured work.")
    st.markdown(workflow_svg(events, control, max_updates, run_active=active), unsafe_allow_html=True)

    raw_status = status_payload.get("status", "not_started")
    status = display_status(raw_status if raw_status else "not_started")
    col1, col2, col3, col4 = st.columns(4)
    accepted = events[events["event"] == "update_accepted"] if not events.empty and "event" in events else pd.DataFrame()
    col1.metric("Accepted updates", len(accepted))
    col2.metric("Global model version", int(accepted["server_version_after"].max()) if not accepted.empty else 0)
    col3.metric("Elapsed time", f"{events['elapsed_seconds'].max():.1f}s" if not events.empty else "0.0s")
    col4.metric("Run status", status)

    st.subheader("Client controls and observable state")
    cards = st.columns(3)
    for card, client_id in zip(cards, CLIENT_IDS):
        with card:
            st.markdown(f"### {client_id} · {states[client_id].title()}")
            client_events = events[events.get("client_id", pd.Series(dtype=str)) == client_id] if not events.empty else pd.DataFrame()
            client_accepted = client_events[client_events["event"] == "update_accepted"] if not client_events.empty and "event" in client_events else pd.DataFrame()
            st.metric("Accepted updates", len(client_accepted))
            selected = st.selectbox("Connectivity", ["connected", "delayed", "disconnected"], index=["connected", "delayed", "disconnected"].index(control.get(client_id, "connected")), key=f"state_{client_id}", disabled=not running)
            if st.button(f"Apply {client_id}", key=f"apply_{client_id}", disabled=not running):
                control[client_id] = selected
                write_control(control)
                st.success(f"{client_id} set to {selected}.")
            if not client_accepted.empty:
                row = client_accepted.iloc[-1]
                downloaded_version = _last_metric(client_events, "model_download_requested", "client_base_version")
                st.write(f"Downloaded model version: v{int(downloaded_version) if _present(downloaded_version) else '—'}")
                st.write(f"Last accepted global version: v{int(row['server_version_after'])}")
                st.write(f"Base version: {int(row['client_base_version'])}")
                st.write(f"Staleness: {int(row['staleness'])} · Weight: {float(row['aggregation_weight']):.3f}")

    if events.empty:
        if raw_status == "completed":
            st.info("Experiment Lab is idle. The previous completed run is archived; start a new Flower experiment or inspect it in Training Analysis.")
        else:
            st.info("No live experiment is loaded. Start a Flower experiment above.")
    else:
        global_validation = events[events["event"] == "global_validation"].copy()
        if not accepted.empty or not global_validation.empty:
            metrics = pd.concat([global_validation.assign(server_version_after=0), accepted], ignore_index=True).sort_values("server_version_after")
            metrics["accuracy_percent"] = metrics["validation_accuracy"] * 100
            st.subheader("Global validation and convergence")
            st.line_chart(metrics.set_index("server_version_after")["accuracy_percent"], y_label="Validation accuracy (%)", x_label="Global model version")
            st.caption("Version 0 is the initial global model. Accuracy is shown exactly as observed, including decreases and fluctuations.")

        st.subheader("Client Participation and Connectivity")
        st.caption("Cumulative counts and shaded intervals are derived only from recorded JSONL events. No event timing is interpolated.")
        participation = participation_figure(events)
        if participation is not None:
            st.plotly_chart(participation, width="stretch")
        else:
            st.info("No accepted-update events are available for the participation graph yet.")
        connectivity = connectivity_timeline_figure(events)
        if connectivity is not None:
            st.plotly_chart(connectivity, width="stretch")
        else:
            st.info("No recorded connectivity transitions are available for the connectivity timeline.")

        st.subheader("Activity timeline")
        event_options = sorted(events["event"].dropna().unique().tolist()) if "event" in events else []
        default_events = [event for event in event_options if event in IMPORTANT_EVENTS]
        client_options = sorted(events["client_id"].dropna().unique().tolist()) if "client_id" in events else []
        filter_col1, filter_col2 = st.columns(2)
        with filter_col1:
            selected_events = st.multiselect("Important event types", event_options, default=default_events)
        with filter_col2:
            selected_clients = st.multiselect("Clients", client_options, default=client_options)
        show_all = st.checkbox("Show complete event history", value=False)
        recent_limit = st.slider("Recent events shown", 5, 50, 20, disabled=show_all)
        feed = event_feed(events, selected_events, selected_clients, show_all, recent_limit)
        if feed:
            for item in feed:
                st.markdown(
                    f"<div style='border-left:5px solid {item['color']}; padding:0.45rem 0.75rem; margin:0.35rem 0; background:#f8fafc;'>"
                    f"<strong>{item['icon']} {item['title']}</strong> · <code>{item['timestamp']}</code> · {item['client']}<br>"
                    f"<span style='color:#475569'>{item['details']}</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No recorded events match the selected filters.")
        with st.expander("Technical raw event records"):
            st.dataframe(events, width="stretch", hide_index=True)

    if PROCESS_LOG.exists() and not process_running():
        log_text = PROCESS_LOG.read_text(encoding="utf-8", errors="replace").strip()
        if log_text:
            with st.expander("Flower process diagnostics", expanded=False):
                st.code(log_text[-8000:])


demonstration_tab, experiment_tab, architecture_tab, training_tab, results_tab = st.tabs([
    "Demonstration", "Experiment Lab", "CNN Architecture", "Training Analysis", "Experimental Results"
])
with demonstration_tab:
    render_demonstration()
with experiment_tab:
    render_experiment_controls()
    live_monitor()
with architecture_tab:
    render_architecture_tab()
with training_tab:
    st.subheader("Recorded training and update analysis")
    st.caption("Select a saved run to inspect genuine recorded local training losses, global validation metrics, staleness and aggregation weights. Replay below uses the original JSONL event order.")
    render_training_tab()
    replay_runs = [run for run in discover_runs() if run.get("events_path")]
    if replay_runs:
        replay_labels = [run["label"] for run in replay_runs]
        replay_label = st.selectbox("Replay an asynchronous event history", replay_labels, key="replay_run")
        replay_run = replay_runs[replay_labels.index(replay_label)]
        replay_events = _run_events(replay_run)
        if not replay_events.empty:
            if "replay_position" not in st.session_state:
                st.session_state.replay_position = len(replay_events)
            st.session_state.replay_position = min(st.session_state.replay_position, len(replay_events))
            previous_col, next_col, slider_col = st.columns([1, 1, 5])
            with previous_col:
                if st.button("← Previous", key="replay_previous", disabled=st.session_state.replay_position <= 0):
                    st.session_state.replay_position -= 1
                    st.rerun()
            with next_col:
                if st.button("Next →", key="replay_next", disabled=st.session_state.replay_position >= len(replay_events)):
                    st.session_state.replay_position += 1
                    st.rerun()
            with slider_col:
                position = st.slider("Event position", 0, len(replay_events), key="replay_position")
            replay_slice = replay_events.iloc[:position]
            st.caption(f"Showing recorded events 1–{position} of {len(replay_events)}. No new experiment is started by replay.")
            replay_accepted = replay_events[replay_events["event"] == "update_accepted"] if "event" in replay_events else pd.DataFrame()
            replay_limit = int(replay_accepted.groupby("client_id").size().max()) if position == len(replay_events) and not replay_accepted.empty else 10
            st.markdown(workflow_svg(replay_slice, _control_at(replay_slice), replay_limit, run_active=False), unsafe_allow_html=True)
            if position:
                row = replay_slice.iloc[-1]
                event = str(row.get("event", "event")).replace("_", " ").title()
                st.info(f"Replay position {position}: {event} · {_event_details(row)}")
with results_tab:
    st.subheader("Recorded experimental results")
    render_results_tab()
