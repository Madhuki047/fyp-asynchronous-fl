# Asynchronous Federated Learning with PneumoniaMNIST

This project is a reproducible research prototype for studying asynchronous federated learning under temporary application-level client disconnections and reconnections in a simulated healthcare setting.

Research question: how do communication delay, temporary client unavailability, update staleness and recovery affect asynchronous federated learning performance, convergence and cost?

The artefact is intended for academic experimentation and demonstration. It is not a clinical system, a production deployment or a physical network-failure test.

## Contributions

The project combines:

- Flower 1.43.0 `ServerApp`/`ClientApp` execution with the Ray simulation runtime.
- Individual asynchronous update acceptance without a synchronous round barrier.
- Version-based staleness-aware interpolation and update validation.
- Reproducible PneumoniaMNIST loading and stratified client partitioning.
- Application-level communication-delay and connectivity-disruption scenarios.
- Server-side buffering and recovery of completed replies.
- JSONL event logging, manifests, checkpoints and saved evaluation summaries.
- Streamlit live monitoring, recorded demonstration playback and analysis views.

Secure aggregation, differential privacy, production authentication, automated bottleneck diagnosis and intelligent client selection are not implemented.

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

Recorded class distributions are:

| Split/client | Normal | Pneumonia | Total |
|---|---:|---:|---:|
| client_0 | 405 | 1,165 | 1,570 |
| client_1 | 405 | 1,165 | 1,570 |
| client_2 | 404 | 1,164 | 1,568 |
| Validation | 135 | 389 | 524 |
| Test | 234 | 390 | 624 |

Exact-image auditing found 18 additional duplicate images within the official training split, three within the test split and eight distinct image hashes shared between training and validation. No exact-image overlap was found between training/test or validation/test. This audit does not establish patient-level independence.

## Asynchronous aggregation

For current server version `t`, client base version `v_i`, and fixed `alpha` in `(0, 1]`:

```text
staleness = t - v_i
weight = alpha / (1 + staleness)
global_next = (1 - weight) * global_current + weight * client_parameters
```

The server increments its global version exactly once per accepted update. Duplicate IDs, invalid versions, mismatched parameters and non-finite parameters are rejected without incrementing the version.

The active Flower aggregator also rejects future base versions, parameter-key mismatches, shape mismatches and dtype mismatches. A rejected update does not create a global-version increment, and the client can continue participating with a new update identifier.

## Connectivity and recovery semantics

Connectivity controls are application-level simulation inputs, not physical network failures. A disconnected client does not receive a new model download, but local computation already in progress is retained. A completed Flower reply observed while disconnected is buffered by the server/application layer. On reconnection it is processed immediately using its original update ID and base version. Duplicate protection ensures one aggregation at most. Recovery status does not change the aggregation equation; only version staleness affects the weight.

The formal scenario profiles are:

| Scenario | Communication | Connectivity |
|---|---|---|
| A | Fixed 0.2-second one-way delay | No disconnections |
| B | Seeded choice from 0.1, 0.2, 0.5 and 1.0 seconds | No disconnections |
| C | Fixed 0.2-second one-way delay | `client_1` disconnected during [0.8, 4.0) and [8.0, 11.0) |
| D | Same variable-delay mechanism as B | Same disconnection schedule as C |

Variable delays are selected deterministically from the configured discrete values. They are injected application-level delays, not measured physical network latency.

## Installation

The project targets Python 3.12 and is intended to run locally on CPU. From a fresh clone, create a new virtual environment and install the pinned project dependencies:

```bash
cd /path/to/fyp-asynchronous-fl
python3.12 --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Apple Silicon, use the Python 3.12 interpreter associated with the local environment. The repository's `requirements.txt` pins the working Flower, Ray, PyTorch, torchvision, MedMNIST, Streamlit and Plotly versions. Do not install a second environment over `.venv`.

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

The dashboard has five sections:

1. **Demonstration** replays saved Flower events for scenarios A--D without starting a new experiment.
2. **Experiment Lab** starts and monitors a genuine Flower/Ray run, including the manual connectivity controls.
3. **CNN Architecture** explains the implemented CNN and, where a compatible checkpoint is available, shows genuine validation-image activations.
4. **Training Analysis** provides replay, client participation, connectivity, convergence and update-level diagnostics.
5. **Experimental Results** presents the saved formal evaluation and supplementary alpha-sensitivity analysis.

The Demonstration section is presentation playback; the Experiment Lab is the live execution interface. In Experiment Lab, choose the refresh interval, updates per client, demonstration budget, local epochs and communication delay, then click **Start Flower experiment**. During training, use each client card to apply `connected`, `delayed` or `disconnected`. The dashboard reads recorded JSONL events and displays accepted updates, buffering, recovery, model versions, staleness, weights and validation metrics. Completed runs remain visible until reset or replacement by a new run.

## Run an automated Flower scenario

```bash
PYTHONPATH=. ./.venv/bin/python experiments/run_async_scenario.py \
  --scenario A \
  --seed 2026 \
  --partition-seed 2026 \
  --output-root results/example_scenario_A \
  --max-updates 30 \
  --run-duration 60 \
  --local-epochs 1 \
  --base-coefficient 0.5 \
  --evaluate-test
```

Replace `A` with `B`, `C` or `D` to run another configured scenario. Each run writes JSONL events, a manifest, a final checkpoint and a status file in its own output directory. The runner supports a fixed partition seed, a separate training/model seed, a maximum accepted-update budget and a time limit. The presentation-ready formal implementation uses the server's configured default coefficient `0.5`; the isolated alpha-sensitivity runner is the supported route for testing alternative coefficients.

The approved formal campaign was executed sequentially with three seeds and separate outputs under `results/formal_stage3_seeded/`. Its saved analysis is under `results/formal_stage4_analysis/`. A typical shell loop for a new, separately named campaign is:

```bash
for scenario in A B C D; do
  for seed in 2026 2027 2028; do
    PYTHONPATH=. ./.venv/bin/python experiments/run_async_scenario.py \
      --scenario "$scenario" \
      --seed "$seed" \
      --partition-seed 2026 \
      --output-root "results/new_campaign/${scenario}_seed_${seed}" \
      --max-updates 30 \
      --run-duration 60 \
      --local-epochs 1 \
      --base-coefficient 0.5 \
      --evaluate-test
  done
done
```

## Verification

```bash
PYTHONPATH=. ./.venv/bin/python -m compileall -q src dashboard experiments
PYTHONPATH=. ./.venv/bin/python -m pytest -q
```

The repository contains the test definitions under `tests/`. A complete preserved terminal transcript proving the historically reported `22 passed` result is not retained in the current artefact, so test definitions and recorded execution evidence should be reported separately. The test suite includes both active Flower-related checks and historical simulator checks; it should not be described as exclusively validating the active Flower runtime without reviewing the individual test files.

## Evidence and limitations

The primary formal evidence is retained in `results/formal_stage3_seeded/` (12 runs: scenarios A--D and seeds 2026--2028). Aggregated descriptive analysis, tables, figures, reproducibility information and findings are in `results/formal_stage4_analysis/`. The centralised reference runs are in `results/centralised/`, and the isolated Scenario D alpha-sensitivity study is in `results/alpha_sensitivity_D/` with analysis in `results/alpha_sensitivity_analysis/`. Earlier live demonstrations, pilot runs and historical records remain separate and should not be combined with the formal population.

The formal configuration used three clients, partition seed `2026`, one local CPU epoch, batch size `32`, Adam with learning rate `0.001`, aggregation coefficient `0.5`, a maximum of 30 accepted updates with a cap of 10 per client, and a 60-second run limit. Validation was recorded after accepted updates and the held-out test set was evaluated at the final run state. Centralised references used the same CNN and official split, with their recorded 10-epoch training configuration; they are a predictive reference rather than a synchronous federated comparison.

The saved formal evidence reports descriptive results only. It distinguishes measured wall-clock execution and client job durations from injected application-level delays and estimated model-payload volume. Average Precision (AP) is calculated with `sklearn.metrics.average_precision_score`; it is not the same as trapezoidal numerical integration of a precision--recall curve. Recovery of participation after reconnection is not evidence of recovery of predictive performance.

The official split contains exact-image duplicates and the dataset does not establish patient-level independence. The application-level disruption model is not a physical network-failure experiment. Flower/Ray scheduling can affect observed asynchronous arrival order, so seeds and partitions are reproducible but exact runtime ordering is recorded evidence rather than a universal determinism claim. The three-client, single-machine setup does not demonstrate production scalability, privacy, security, clinical effectiveness or generalisation to other healthcare populations.

The active runtime retains Flower's currently supported local simulation path, including the repository's existing `run_simulation` usage and its deprecation warning. This warning is a compatibility limitation, not evidence that the implementation is synchronous.

Seeds and partitions are reproducible. Exact asynchronous arrival order may vary with Flower/Ray scheduling and is recorded as an observed result rather than claimed to be fully deterministic.

## Preservation and review package

The historical pre-Flower snapshot is `archive/stage2-pre-flower-20261201-082445.tar.gz`. The pre-review release snapshot is `archive/pre-review-release-20261205.tar.gz`. These archive files are retained locally as historical evidence and are intentionally not included in the private GitHub repository.

Do not include `.venv/`, `.pytest_cache/`, `__pycache__/`, `.DS_Store`, `results/flower_live/history/`, or transient `demo.pid` files in a review ZIP. Retain the source, tests, documentation, representative result files, `requirements.txt`, the dataset integrity metadata, and one representative checkpoint only if the ZIP size permits. Do not publish the dataset or private machine-specific paths publicly without checking project and dataset terms.

Historical archives are retained locally as evidence and are not part of the GitHub review repository. Checkpoint files and downloaded datasets can be large or contain derived artefacts; review their size and redistribution terms before adding any of them to a submission package.
