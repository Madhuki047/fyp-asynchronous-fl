"""Deterministic, JSON-compatible profiles for automated Flower experiments."""

from __future__ import annotations

import random
from typing import Any


VARIABLE_DELAY_VALUES = (0.1, 0.2, 0.5, 1.0)


def build_scenario(name: str, seed: int) -> dict[str, Any]:
    """Return an explicit scenario profile without touching runtime state.

    Delays are application-level one-way delays applied independently to the
    server-to-client dispatch and client-to-server reply availability paths.
    Scenarios C and D intentionally share the same schedule; B and D share the
    same delay seed and values.
    """

    name = name.upper()
    if name not in {"A", "B", "C", "D"}:
        raise ValueError("scenario must be one of A, B, C or D")

    schedule = []
    if name in {"C", "D"}:
        schedule = [
            {"client_id": "client_1", "start_seconds": 0.8, "end_seconds": 4.0},
            {"client_id": "client_1", "start_seconds": 8.0, "end_seconds": 11.0},
        ]

    return {
        "scenario": name,
        "description": {
            "A": "Fixed baseline delay, no disconnections",
            "B": "Seeded variable delays, no disconnections",
            "C": "Fixed baseline delay with temporary disconnections",
            "D": "Seeded variable delays with temporary disconnections",
        }[name],
        "delay_mode": "variable" if name in {"B", "D"} else "fixed",
        "fixed_delay_seconds": 0.2,
        "variable_delay_values_seconds": list(VARIABLE_DELAY_VALUES),
        "delay_seed": int(seed),
        "connectivity_schedule": schedule,
        "connectivity_policy": "buffer_completed_reply_until_reconnection",
        "delay_policy": "non_blocking_one_way_application_delay",
    }


def delay_for(profile: dict[str, Any], client_id: str, update_number: int) -> float:
    """Return a reproducible delay for a logical client update."""

    if profile.get("delay_mode") == "fixed":
        return float(profile.get("fixed_delay_seconds", 0.0))
    values = tuple(float(item) for item in profile.get("variable_delay_values_seconds", VARIABLE_DELAY_VALUES))
    if not values:
        return 0.0
    client_index = int(client_id.rsplit("_", 1)[1])
    random_seed = int(profile.get("delay_seed", 2026)) + client_index * 100_003 + int(update_number) * 1_009
    return random.Random(random_seed).choice(values)


def scheduled_connectivity_state(profile: dict[str, Any], client_id: str, elapsed_seconds: float) -> str:
    """Return the scheduled state; schedules are connected outside intervals."""

    for interval in profile.get("connectivity_schedule", []):
        if interval["client_id"] != client_id:
            continue
        if float(interval["start_seconds"]) <= elapsed_seconds < float(interval["end_seconds"]):
            return "disconnected"
    return "connected"
