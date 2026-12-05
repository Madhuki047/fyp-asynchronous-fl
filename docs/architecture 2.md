# Asynchronous FL architecture and experimental protocol

## Scope

The prototype studies asynchronous federated learning under simulated intermittent connectivity. The three clients represent simulated participants, not hospitals or clinical systems. The original connectivity artefact remains unchanged as historical evidence.

## Components

- `src/data/`: official MedMNIST loading, normalisation and deterministic client partitioning.
- `src/models/`: the shared PyTorch CNN (Stage 1).
- `src/simulation/`: deterministic discrete-event scheduling and connectivity state (Stages 2–3).
- `src/server/`: asynchronous update acceptance, versioning, staleness and interpolation (Stage 2).
- `src/evaluation/`: predictive, convergence, communication, computation and recovery metrics (Stage 4).
- `tests/`: unit and integration tests for deterministic behaviour.

The custom discrete-event simulator is the orchestration mechanism. Flower 1.43.0 will not be used to run the experiments: its standard simulation abstractions are round-oriented and would risk introducing an implicit synchronisation barrier. Flower is retained in the environment only for future API comparison or parameter-serialisation experiments; it is not a core runtime dependency unless a later implementation demonstrates a genuine benefit without changing the asynchronous semantics.

## Aggregation rule

When the server has version `t` and receives a client model `w_i` trained from version `v_i`, staleness is:

```text
s_i = t - v_i
```

The accepted update is applied as:

```text
alpha_i = alpha / (1 + s_i)
w_(t+1) = (1 - alpha_i) * w_t + alpha_i * w_i
```

`alpha` is a fixed configurable base aggregation coefficient and must satisfy `0 < alpha <= 1`. It represents the maximum fraction of the current global model that one fresh client update can replace. The factor `1 / (1 + s_i)` discounts older updates without collapsing the update weight to one. The server increments its model version once per accepted update.

The aggregation rule will be tested independently for coefficient bounds, fresh and stale updates, parameter interpolation and version increments.

## Connectivity semantics

All scenarios use one policy. Local computation continues after it has started, even if the client disconnects. An upload is attempted after computation and simulated communication delay. If the client is connected at upload completion, the update is accepted. If it is disconnected, the completed update is buffered and retried at reconnection; it is not duplicated. A new local job is not started until the prior job has been accepted or cancelled. A client that reconnects records recovery latency from reconnection to its first accepted update.

## Scenarios

- **A — Normal:** connected clients and fixed baseline communication delays.
- **B — Variable delays:** connected clients and seeded variable communication delays.
- **C — Disconnection/reconnection:** fixed baseline delays plus scheduled temporary disconnections and reconnections.
- **D — Combined:** variable delays plus the same disconnection/reconnection schedule as C.

The same partitions, initial weights, local training configuration, client-selection policy and evaluation set are used in every scenario.

## Evaluation protocol

Results are compared at equal simulated time and equal accepted-update counts. Equal-update comparisons are reported only for update counts reached by every run being compared. Metrics include predictive performance, convergence, attempted/accepted/rejected/cancelled updates, payload bytes, simulated communication delay, local computation workload and duration, staleness, and reconnection-to-first-accepted-update latency. Simulated communication time is never described as measured network latency.

## Replay dashboard boundary

The future presentation layer will be a separate lightweight Streamlit application, subject to compatibility verification. It will read completed experiment artefacts rather than execute training or scheduling. Each run should export structured event records with `run_id`, `scenario`, `simulated_time`, `client_id`, `event_type`, `connectivity_state`, `update_id`, `model_version`, `staleness`, `status`, and relevant duration/byte fields. Separate metric records should contain `simulated_time`, `accepted_updates`, predictive metrics and convergence values. This supports deterministic replay, scenario filtering and comparison without adding live concurrency or changing scientific results.

