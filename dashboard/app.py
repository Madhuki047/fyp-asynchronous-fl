"""Responsive live/replay interface for the Flower asynchronous experiment."""

from __future__ import annotations

import json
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


st.set_page_config(page_title="Async FL research interface", layout="wide")
st.title("Asynchronous Federated Learning")
st.caption("Flower execution • application-level connectivity controls • recorded outcomes are never smoothed or fabricated")

ROOT = Path(__file__).resolve().parents[1]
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


def archive_previous_live_run() -> None:
    if not OUTPUT_PATH.exists():
        return
    history = LIVE_DIR / "history"
    history.mkdir(parents=True, exist_ok=True)
    destination = history / time.strftime("%Y%m%d-%H%M%S")
    destination.mkdir(exist_ok=True)
    for path in (OUTPUT_PATH, MANIFEST_PATH, CHECKPOINT_PATH, STATUS_PATH, PROCESS_LOG):
        if path.exists():
            shutil.copy2(path, destination / path.name)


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
    archive_previous_live_run()
    OUTPUT_PATH.unlink(missing_ok=True)
    MANIFEST_PATH.unlink(missing_ok=True)
    CHECKPOINT_PATH.unlink(missing_ok=True)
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


active_before_controls = process_running() or read_status().get("status") in {"starting", "running"}

with st.sidebar:
    st.header("Experiment controls")
    refresh_seconds = st.slider("Automatic refresh (seconds)", 1, 10, 2)
    max_updates = st.slider("Updates per client", 1, 20, 5, disabled=active_before_controls)
    duration = st.slider("Demonstration budget (seconds)", 30, 900, 300, step=30, disabled=active_before_controls)
    local_epochs = st.slider("Local training epochs", 1, 5, 1, disabled=active_before_controls)
    communication_delay = st.slider("Baseline communication delay (seconds)", 0.0, 5.0, 0.0, step=0.5, disabled=active_before_controls)
    if st.button("Start live demonstration", type="primary", disabled=active_before_controls):
        if start_demo(max_updates, duration, local_epochs, communication_delay):
            st.success("Flower experiment started in a separate process.")
        else:
            st.warning("An experiment is already running.")
    if st.button("Stop live demonstration", disabled=not active_before_controls):
        stop_demo()
        st.warning("Flower experiment stop requested.")
    if st.button("Reset connectivity controls"):
        write_control({client_id: "connected" for client_id in CLIENT_IDS})
        st.success("Connectivity controls reset.")
    st.info("Controls are application-level simulation inputs. Local computation already in progress is retained; completed replies are buffered until reconnection.")


@st.fragment(run_every=refresh_seconds)
def live_monitor() -> None:
    events = read_events()
    control = read_control()
    states = derive_states(events, control, max_updates)

    st.subheader("Live Flower network")
    st.plotly_chart(network_figure(states), use_container_width=True)

    running = process_running()
    status_payload = read_status()
    status = display_status("running" if running else status_payload.get("status", "not_started" if not OUTPUT_PATH.exists() else "completed"))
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
                st.write(f"Global version: {int(row['server_version_after'])}")
                st.write(f"Base version: {int(row['client_base_version'])}")
                st.write(f"Staleness: {int(row['staleness'])} · Weight: {float(row['aggregation_weight']):.3f}")

    if events.empty:
        st.info("No run is loaded. Start the live demonstration from the sidebar.")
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
            st.plotly_chart(participation, use_container_width=True)
        else:
            st.info("No accepted-update events are available for the participation graph yet.")
        connectivity = connectivity_timeline_figure(events)
        if connectivity is not None:
            st.plotly_chart(connectivity, use_container_width=True)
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
            st.dataframe(events, use_container_width=True, hide_index=True)

    if PROCESS_LOG.exists() and not process_running():
        log_text = PROCESS_LOG.read_text(encoding="utf-8", errors="replace").strip()
        if log_text:
            with st.expander("Flower process diagnostics", expanded=False):
                st.code(log_text[-8000:])


live_monitor()
