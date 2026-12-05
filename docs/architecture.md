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

Partitions, initialisation, local training configuration, aggregation policy and evaluation data remain fixed across scenarios. Only the stated delay and connectivity factors vary.

## Evaluation and logging

Comparisons are made at equal simulated/observed elapsed time and equal accepted-update count. An equal-update comparison is emitted only when every run in that comparison reaches the requested count. Metrics include validation and final-test loss, accuracy, precision, recall, F1, ROC-AUC, PR-AUC (average precision from positive-class probabilities), confusion matrices, prediction distributions, convergence, accepted/rejected/duplicate updates, local computation duration, communication delay, version staleness, aggregation weight and recovery latency. JSONL event records contain the client, update, versions, event type, status and timing fields needed for replay. Each run also writes a manifest, final checkpoint and status file. Seeds and partitions are reproducible, but Flower/Ray scheduling order is recorded rather than assumed deterministic.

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

The submitted pre-Flower tree is preserved at `archive/stage2-pre-flower-20261201-082445.tar.gz`. The current pre-review release is preserved at `archive/pre-review-release-20261205.tar.gz`. The repository has no usable Git metadata in this checkout, so these archives are local history snapshots instead of commits.
