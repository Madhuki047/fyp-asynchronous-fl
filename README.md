# Asynchronous Federated Learning with PneumoniaMNIST

This project is a reproducible research prototype for studying asynchronous federated learning under temporary application-level client disconnections and reconnections in a simulated healthcare setting.

Research question: how do communication delay, temporary client unavailability, update staleness and recovery affect asynchronous federated learning performance, convergence and cost?

## Current architecture

The active implementation uses Flower 1.43.0 `ServerApp`/`ClientApp` messages with the local Ray simulation runtime. The server sends independent model-training messages, polls replies without a round barrier, validates each update, and aggregates it immediately. Streamlit/Plotly is presentation-only and replays the JSONL records produced by the Flower experiment.

The older deterministic scheduler remains historical evidence in `src/simulation/` and `src/clients/`; it is not the active Flower execution path.

## Model and training configuration

The CNN accepts `(N, 1, 28, 28)` grayscale images:

```text
Conv2d(1, 16, 3, padding=1) -> ReLU -> MaxPool2d(2)
Conv2d(16, 32, 3, padding=1) -> ReLU -> MaxPool2d(2)
Flatten(32*7*7) -> Linear(1568, 64) -> ReLU -> Linear(64, 2)
```

It has 105,346 trainable parameters. Local training uses cross-entropy, Adam, learning rate `0.001`, batch size `32`, one CPU epoch by default, and a fresh optimizer for every local job. The server initializes the model with seed `2026`; client data-loader seeds are derived from that seed and client index.

## Data and partitions

PneumoniaMNIST is loaded from `data/medmnist/pneumoniamnist.npz` using the official splits:

| Split | Samples |
|---|---:|
| Train | 4,708 |
| Validation | 524 |
| Test | 624 |

The training split is deterministically stratified across three non-overlapping clients with seed `2026`: 1,570, 1,570 and 1,568 samples. The validation split is used during a run; the held-out test split is evaluated once at completion and is not used for training or model selection.

## Asynchronous aggregation

For current server version `t`, client base version `v_i`, and fixed `alpha` in `(0, 1]`:

```text
staleness = t - v_i
weight = alpha / (1 + staleness)
global_next = (1 - weight) * global_current + weight * client_parameters
```

The server increments its global version exactly once per accepted update. Duplicate IDs, invalid versions, mismatched parameters and non-finite parameters are rejected without incrementing the version.

## Connectivity and recovery semantics

Connectivity controls are application-level simulation inputs, not physical network failures. A disconnected client does not receive a new model download, but local computation already in progress is retained. A completed Flower reply observed while disconnected is buffered by the server/application layer. On reconnection it is processed immediately using its original update ID and base version. Duplicate protection ensures one aggregation at most. Recovery status does not change the aggregation equation; only version staleness affects the weight.

## Installation

The project targets Python 3.12 and is intended to run locally on CPU. From a fresh clone, create a new virtual environment and install the pinned project dependencies:

```bash
cd /path/to/fyp-asynchronous-fl
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
# Required by src/data/pneumonia_mnist.py; not currently listed in requirements.txt
python -m pip install medmnist==3.0.2 torchvision==0.29.2
```

On Apple Silicon, use the Python 3.12 interpreter associated with the local environment. The repository's `requirements.txt` pins the working Flower, Ray, PyTorch, Streamlit and Plotly versions; the two explicit dataset-loader packages above match the current release environment. Do not install a second environment over `.venv`.

### Download and prepare PneumoniaMNIST

The dataset is downloaded on first use by the existing loader in `src/data/pneumonia_mnist.py`. It stores the official PneumoniaMNIST archive under `data/medmnist/`, creates the official `train`, `val` and `test` splits, converts images to one grayscale channel and applies the fixed normalisation `(mean=0.5, std=0.5)`. The training split is then partitioned deterministically across the three simulated clients with seed `2026`; validation and test data remain separate.

After activating the environment, prepare the dataset with:

```bash
mkdir -p data/medmnist
PYTHONPATH=. python -c "from src.data.pneumonia_mnist import load_pneumonia_mnist; datasets = load_pneumonia_mnist(root='data/medmnist', download=True); print({split: len(dataset) for split, dataset in datasets.items()})"
```

The expected official split sizes are `train=4708`, `val=524` and `test=624`. The downloaded `.npz` file is local data and is intentionally excluded from Git by `.gitignore`; each new clone downloads its own copy. Do not commit the dataset.

## Run the dashboard

```bash
./.venv/bin/streamlit run dashboard/app.py
```

In the sidebar, choose the refresh interval, updates per client, demonstration budget, local epochs and communication delay. Click **Start live demonstration**. During training, use each client card to apply `connected`, `delayed` or `disconnected`. The dashboard displays actual connectivity events, accepted updates, buffering, recovery latency, model versions, staleness, weights and validation metrics. Previous live outputs are archived under `results/flower_live/history/` before a new run starts.

## Run Flower directly

```bash
FLOWER_OUTPUT=results/flower_live/events.jsonl \
FLOWER_CONTROL=results/flower_live/control.json \
FLOWER_STATUS=results/flower_live/run_status.json \
FLOWER_MANIFEST=results/flower_live/run_manifest.json \
FLOWER_CHECKPOINT=results/flower_live/global_model_final.pt \
FLOWER_MAX_UPDATES=1 \
FLOWER_RUN_DURATION=60 \
FLOWER_LOCAL_EPOCHS=1 \
FLOWER_COMMUNICATION_DELAY=0 \
PYTHONPATH=. ./.venv/bin/python experiments/run_flower_normal.py
```

Each run writes JSONL events, a run manifest, a final checkpoint and a status file. The checkpoint contains the model state, architecture, global version, seed, training configuration, dataset sizes and final test metrics.

## Verification

```bash
PYTHONPATH=. ./.venv/bin/python -m compileall -q src dashboard experiments
PYTHONPATH=. ./.venv/bin/python -m pytest -q
```

## Evidence and limitations

Existing representative evidence is retained in `results/flower_live/`, `results/flower_normal/`, `results/stage2_normal/` and `results/connectivity_log.csv`. The current release does not yet implement full scenario A–D comparative experiments, a centralised-training lab, alternative recovery policies, or a separate test-evaluation report page. Flower's `run_simulation` API is deprecated but intentionally retained for this review release because it is the currently working local Flower/Ray execution path.

Seeds and partitions are reproducible. Exact asynchronous arrival order may vary with Flower/Ray scheduling and is recorded as an observed result rather than claimed to be fully deterministic.

## Preservation and review package

The historical pre-Flower snapshot is `archive/stage2-pre-flower-20261201-082445.tar.gz`. The pre-review release snapshot is `archive/pre-review-release-20261205.tar.gz`. These archive files are retained locally as historical evidence and are intentionally not included in the private GitHub repository.

Do not include `.venv/`, `.pytest_cache/`, `__pycache__/`, `.DS_Store`, `results/flower_live/history/`, or transient `demo.pid` files in a review ZIP. Retain the source, tests, documentation, representative result files, `requirements.txt`, the dataset integrity metadata, and one representative checkpoint only if the ZIP size permits. Do not publish the dataset or private machine-specific paths publicly without checking project and dataset terms.
