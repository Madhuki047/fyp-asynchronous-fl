"""Minimal Flower 1.43 message-flow proof.

This is deliberately separate from the research implementation.  It proves that
the installed Flower runtime can dispatch independent messages to three
ClientApps and that a ServerApp can pull replies independently, without using
``send_and_receive`` or a synchronous strategy round.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from flwr.clientapp import ClientApp
from flwr.common import ConfigRecord, Message, RecordDict
from flwr.serverapp import ServerApp
from flwr.simulation import run_simulation


client_app = ClientApp()


@client_app.train()
def train(message: Message, context) -> Message:
    request_id = str(message.content["config"]["request_id"])
    return Message(
        content=RecordDict(
            {"config": ConfigRecord({"request_id": request_id, "client_node": context.node_id})}
        ),
        reply_to=message,
    )


server_app = ServerApp()


@server_app.main()
def main(grid, context) -> None:
    deadline = time.monotonic() + 30.0
    node_ids = []
    while not node_ids and time.monotonic() < deadline:
        node_ids = sorted(grid.get_node_ids())
        if not node_ids:
            time.sleep(0.1)
    requests = [
        Message(
            content=RecordDict({"config": ConfigRecord({"request_id": f"poc-{i}"})}),
            dst_node_id=node_id,
            message_type="train",
            ttl=30.0,
            group_id=f"poc-{i}",
        )
        for i, node_id in enumerate(node_ids)
    ]
    message_ids = list(grid.push_messages(requests))
    pending = set(message_ids)
    replies = []
    while pending:
        pulled = list(grid.pull_messages(reply_to_message_ids=list(pending)))
        for reply in pulled:
            pending.discard(reply.metadata.reply_to_message_id)
            replies.append(
                {
                    "request_id": reply.content["config"]["request_id"],
                    "client_node": int(reply.content["config"]["client_node"]),
                }
            )

    output = Path("results/flower_poc.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"sent": len(requests), "replies": replies}, indent=2) + "\n")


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
