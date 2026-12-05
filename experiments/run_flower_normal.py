"""Run the Stage 2 Flower asynchronous normal-connectivity experiment."""

from __future__ import annotations

from flwr.simulation import run_simulation

from src.flower_async.client_app import client_app
from src.flower_async.server_app import server_app


if __name__ == "__main__":
    run_simulation(
        server_app=server_app,
        client_app=client_app,
        num_supernodes=3,
        backend_name="ray",
        backend_config={
            "init_args": {"num_cpus": 4, "include_dashboard": False},
            "client_resources": {"num_cpus": 1},
        },
        verbose_logging=False,
    )
