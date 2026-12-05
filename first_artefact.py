
from pathlib import Path
import csv

# Simulated clients, not real hospitals
clients = {
    "Hospital_A": "connected",
    "Hospital_B": "connected",
    "Hospital_C": "connected",
}

events = []

def record(time, client, status):
    clients[client] = status
    events.append({
        "time": time,
        "client": client,
        "status": status
    })
    print(f"Time {time}: {client} -> {status}")

# Controlled communication scenario
record(0, "Hospital_A", "connected")
record(0, "Hospital_B", "connected")
record(0, "Hospital_C", "connected")
record(5, "Hospital_B", "disconnected")
record(10, "Hospital_B", "connected")

# Check the expected outcome
assert len(events) == 5
assert all(status == "connected" for status in clients.values())

# Save reproducible output
Path("results").mkdir(exist_ok=True)

with open("results/connectivity_log.csv", "w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["time", "client", "status"]
    )
    writer.writeheader()
    writer.writerows(events)

print("\nPASS: Client B reconnected successfully")
print("Saved: results/connectivity_log.csv")