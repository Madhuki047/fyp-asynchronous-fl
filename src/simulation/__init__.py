"""Deterministic discrete-event simulation primitives."""

from .events import DuplicateEventError, EventScheduler, SimulationEvent

__all__ = ["DuplicateEventError", "EventScheduler", "SimulationEvent"]
