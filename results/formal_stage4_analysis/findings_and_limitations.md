# Formal Stage 4 findings and limitations

This document is generated from the 12 completed Stage 3 runs. Values are descriptive; n=3 per scenario and no significance claims are made.

## Scope

The campaigns used the frozen Flower implementation, official PneumoniaMNIST splits, partition seed 2026, seeds 2026–2028, one local epoch, batch size 32, Adam at 0.001, CPU execution, alpha=0.5, 30 accepted updates (10/client cap), and 60 seconds maximum duration. Held-out test evaluation was performed once at the final run state.

## Interpretation

Scenario A is the fixed-delay asynchronous reference. B changes application-level one-way delay; C adds the predefined client_1 disconnection schedule; D combines those conditions. Update arrival order remains runtime-observed under Flower/Ray, so identical seeds do not guarantee identical asynchronous ordering.

Mean ± sample SD tables and individual-run evidence are in the CSV/JSON files in this directory. Average Precision (AP) is sklearn `average_precision_score`; it is not described as trapezoidal PR-curve integration.

## Measurement definitions

- Validation metrics are recorded after each accepted update; test metrics are held-out and recorded once at final state.
- Staleness is `server_version_before - client_base_version`; aggregation weight is `0.5 / (1 + staleness)`.
- Recovery latency is the recorded interval from reconnection to the first accepted resumed update; recovery episodes are counted from `recovery_completed` events.
- Computation duration is the client-reported local training duration. Elapsed duration is observed wall-clock time in the run records.
- Communication bytes are estimated tensor payload bytes from recorded model exchanges; protocol framing, transport overhead and physical network traffic are not measured. Delay totals are injected application-level delays, not network measurements.

## Limitations

- Only three repetitions per scenario are available; effect sizes are descriptive and uncertainty is substantial.
- The fixed per-client update cap enforces balanced final participation and therefore does not establish algorithmic fairness.
- Connectivity is an application-level simulation layered over Flower/Ray, not a physical network failure experiment.
- PneumoniaMNIST is small and contains exact-image duplicates within the official training and test splits; official splits were preserved and not modified.
- Equal-time tables use the last genuinely observed accepted-update state at or before each time point. Rows are marked ineligible when a run had not reached the time or had no observation; no interpolation is performed.
- Centralised and asynchronous FL training budgets differ in optimisation exposure, so their comparison is a predictive reference rather than a synchronous-FL comparison.
