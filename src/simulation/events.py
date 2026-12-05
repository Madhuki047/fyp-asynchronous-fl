"""A deterministic simulation clock and event scheduler."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from typing import Any, Callable, Dict, List


class DuplicateEventError(ValueError):
    """Raised when an event ID is scheduled more than once."""


@dataclass(order=True, frozen=True)
class SimulationEvent:
    """An event ordered by simulated time, then insertion sequence."""

    simulated_time: float
    sequence: int
    event_id: str = field(compare=True)
    event_type: str = field(compare=False)
    payload: Dict[str, Any] = field(compare=False, default_factory=dict)


class EventScheduler:
    """Single-threaded deterministic scheduler independent of wall-clock time."""

    def __init__(self) -> None:
        self.current_time = 0.0
        self._next_sequence = 0
        self._queue: List[SimulationEvent] = []
        self._scheduled_ids: set[str] = set()
        self._processed_ids: set[str] = set()
        self.event_log: List[Dict[str, Any]] = []
        self._handlers: Dict[str, Callable[[SimulationEvent], None]] = {}

    def register_handler(self, event_type: str, handler: Callable[[SimulationEvent], None]) -> None:
        if event_type in self._handlers:
            raise ValueError(f"handler already registered for {event_type}")
        self._handlers[event_type] = handler

    def schedule(
        self,
        event_id: str,
        event_type: str,
        simulated_time: float,
        payload: Dict[str, Any] | None = None,
    ) -> SimulationEvent:
        if event_id in self._scheduled_ids or event_id in self._processed_ids:
            raise DuplicateEventError(f"event ID already used: {event_id}")
        if simulated_time < self.current_time:
            raise ValueError("cannot schedule an event in the past")
        if event_type not in self._handlers:
            raise ValueError(f"no handler registered for {event_type}")
        event = SimulationEvent(
            simulated_time=float(simulated_time),
            sequence=self._next_sequence,
            event_id=event_id,
            event_type=event_type,
            payload=dict(payload or {}),
        )
        self._next_sequence += 1
        self._scheduled_ids.add(event_id)
        heapq.heappush(self._queue, event)
        return event

    def log(self, event_type: str, **fields: Any) -> None:
        record = {
            "simulated_time": self.current_time,
            "event_type": event_type,
            **fields,
        }
        self.event_log.append(record)

    def run(self, until: float | None = None, max_events: int | None = None) -> List[Dict[str, Any]]:
        processed = 0
        while self._queue:
            if max_events is not None and processed >= max_events:
                break
            event = self._queue[0]
            if until is not None and event.simulated_time > until:
                break
            heapq.heappop(self._queue)
            self._scheduled_ids.remove(event.event_id)
            self._processed_ids.add(event.event_id)
            self.current_time = event.simulated_time
            self.log(
                "event_dispatched",
                event_id=event.event_id,
                dispatched_event_type=event.event_type,
            )
            self._handlers[event.event_type](event)
            processed += 1
        return list(self.event_log)
