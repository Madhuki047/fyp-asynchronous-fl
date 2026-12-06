# Asynchronous FL architecture and experimental protocol

## Recommendation and implementation status

The active research path uses Flower 1.43.0 as the federated execution and message-transport framework. `ServerApp` dispatches independent `Message` objects through `Grid.push_messages`; the server polls replies with `Grid.pull_messages` and aggregates each reply immediately. This avoids Flower's round-oriented built-in strategies and has no synchronous round barrier.

Flower's deprecated `run_simulation` entry point is currently used because it is the simplest local Apple-Silicon-compatible way to run `ServerApp` and `ClientApp` with three concurrent Ray actors in Flower 1.43.0. The old deterministic scheduler remains historical Stage 2 evidence and is not used by the active Flower experiment. Ray is a runtime dependency, not part of the scientific algorithm.

## Architecture

```text
PneumoniaMNIST train split -> deterministic partitions -> ClientApps
                                      | independent Flower Messages
                                      v
                           Flower Grid / Ray runtime
                                      v
             ServerApp -> versioned async aggregator -> global model
                         |                         |
                         +--> held-out validation +--> JSONL replay log
                                                        |
                                                        v
                                                Streamlit/Plotly dashboard
```

The official validation split is used for global development metrics during a run. The official test split is evaluated once at the end of a completed run and is never used for client optimisation or model selection. Client optimisation does not evaluate on its training data.

## Client lifecycle

1. The server sends each connected client its current global parameters and `base_version` in an independent Flower message.
2. The client loads that model, selects its deterministic training partition, and performs local CPU training. Connectivity state is separate from local computation state.
3. The client returns one update message containing parameters, update ID, base version, sample count, training loss and measured local computation duration.
4. The server processes whichever reply arrives first. It validates IDs, parameter keys/shapes/dtypes, finite values, non-negative versions and future-version claims. A duplicate update is rejected and cannot increment the server version.
5. For server version `t` and client base version `v_i`, version staleness is `s_i = t - v_i`. It is distinct from elapsed wall-clock time.

## Aggregation

```text
weight_i = alpha / (1 + s_i)
global_next = (1 - weight_i) * global_current + weight_i * client_parameters
```

`alpha` is fixed per experiment and must satisfy `0 < alpha <= 1`. It is the maximum contribution of a fresh update (`s_i = 0`); the staleness factor monotonically discounts updates trained from older global versions. The server increments exactly once for every accepted update.

## Connectivity policy

The active Flower path uses one application-level policy across all scenarios. A disconnected client is not given a new model download. Local computation already in progress is not cancelled. When a completed Flower reply is observed while the client is marked disconnected, the server retains that reply in an application-level buffer. Reconnection processes the buffered reply immediately; the original update ID and base version are preserved, and duplicate protection ensures it is aggregated at most once. This is not a physical network failure or client-side retransmission model. Recovery-aware aggregation is not used: the aggregator considers only version staleness. No new local job starts until the prior update is accepted. Recovery latency is measured from reconnection to the first accepted buffered update.

## Scenarios

- **A:** normal connectivity, fixed baseline communication delays.
- **B:** variable seeded communication delays, no disconnections.
- **C:** temporary disconnections/reconnections, fixed baseline delays.
- **D:** the same interruption policy and schedule as C, combined with variable delays.

The automated runner keeps `partition_seed=2026` fixed across repetitions while
the training/model seed may be 2026, 2027 or 2028. Partitions, local training
configuration, aggregation policy and evaluation data remain fixed across
scenarios; only the stated delay, connectivity and training seed factors vary.

The automated profiles are implemented in `src/flower_async/scenarios.py` and
executed by `experiments/run_async_scenario.py`. Scenarios B and D use the same
seeded delay values (`0.1`, `0.2`, `0.5` and `1.0` seconds); Scenarios C and D
use the same two `client_1` interruption intervals. The pilot runner writes a
new output directory and refuses to overwrite an existing one.

The automated delay is an application-level one-way delay. Due-time queues hold
server-to-client model dispatches and client-to-server reply availability
without sleeping in the server send loop, so one client's delay does not block
unrelated clients. It is not a physical-network measurement. Estimated
communication volume is the tensor payload size for one model download plus one
model upload per completed job; protocol framing and transport overhead are
excluded. Elapsed time and local computation duration remain observed
wall-clock measurements.

## Evaluation and logging

Comparisons are made at equal simulated/observed elapsed time and equal accepted-update count. An equal-update comparison is emitted only when every run in that comparison reaches the requested count. Metrics include validation and final-test loss, accuracy, precision, recall, F1, ROC-AUC, PR-AUC (average precision from positive-class probabilities), confusion matrices, prediction distributions, convergence, accepted/rejected/duplicate updates, local computation duration, communication delay, version staleness, aggregation weight and recovery latency. JSONL event records contain the client, update, versions, event type, status and timing fields needed for replay. Each run also writes a manifest, final checkpoint and status file. Seeds and partitions are reproducible, but Flower/Ray scheduling order is recorded rather than assumed deterministic.

Pilot experiments intentionally set `evaluate_test=false`. They assess the
validation trajectory only; the held-out test set should be evaluated once per
completed final research run after the experimental configuration is frozen.

Example validation-only pilot command:

```bash
./.venv/bin/python experiments/run_async_scenario.py \
  --scenario A \
  --seed 2026 \
  --run-duration 60 \
  --max-updates-per-client 10
```

Replace `A` with `B`, `C` or `D`. Each run is written below
`results/automated/scenario_<scenario>_seed_<seed>/` and includes the scenario
profile, JSONL events, manifest, status and checkpoint.

The stopping rule is 30 accepted updates (10 per client) when all work drains,
or the wall-clock budget. At budget expiry, no new delayed jobs are launched;
already-returned replies may drain, while disconnected buffered replies remain
recorded and the run terminates as `time_budget_expired`.

## Live dashboard boundary

`dashboard/app.py` is presentation-only. It starts the bounded Flower demonstration,
reads the append-only JSONL event stream, refreshes automatically, renders a
server/three-client network view, and writes per-client application-level
connectivity controls. It does not train models, aggregate parameters or
fabricate runtime state. A client disconnected through the dashboard continues
local computation; its completed Flower reply is buffered by the server and is
accepted after reconnection. Baseline communication delay is configurable and
is logged separately from measured local computation duration. The dashboard archives prior live-run outputs under `results/flower_live/history/` before starting a new run.

## Preservation

The submitted pre-Flower tree is preserved at `archive/stage2-pre-flower-20261201-082445.tar.gz`. The current pre-review release is preserved at `archive/pre-review-release-20261205.tar.gz`. These archives remain local historical snapshots; the active review repository is maintained through Git history.
