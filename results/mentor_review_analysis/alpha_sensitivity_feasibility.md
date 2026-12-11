# Alpha sensitivity feasibility (read-only assessment)

The aggregation implementation accepts `0 < alpha <= 1`, and `server_app.py`
reads `base_coefficient` from Flower's run configuration. However, the current
`experiments/run_async_scenario.py` only parses `--base-coefficient`; it does
not place that value in the environment or Flower run configuration. The
server therefore falls back to alpha=0.5. Passing `--base-coefficient 0.2` or
`1.0` to the current runner is not a valid sensitivity experiment and must not
be treated as one.

After explicit approval, the smallest safe approach is an isolated runner
change or wrapper that demonstrably propagates the alpha value to the server,
with a new output root such as `results/alpha_sensitivity_D/`. The proposed
commands would then be:

```bash
./.venv/bin/python experiments/run_async_scenario.py --scenario D --seed 2026 --partition-seed 2026 --output-root results/alpha_sensitivity_D/alpha_0_2 --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 0.2 --with-test-evaluation
./.venv/bin/python experiments/run_async_scenario.py --scenario D --seed 2026 --partition-seed 2026 --output-root results/alpha_sensitivity_D/alpha_0_5 --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 0.5 --with-test-evaluation
./.venv/bin/python experiments/run_async_scenario.py --scenario D --seed 2026 --partition-seed 2026 --output-root results/alpha_sensitivity_D/alpha_1_0 --max-updates-per-client 10 --run-duration 60 --local-epochs 1 --base-coefficient 1.0 --with-test-evaluation
```

The approved design should run all three alpha values for seeds 2026–2028,
for nine isolated runs, retaining Scenario D's fixed schedule, seeded variable
delays, partitions, model/training settings, 30 accepted updates and 60-second
budget. Compare held-out accuracy, precision, recall, F1-score, ROC-AUC,
Average Precision, loss, convergence, staleness, weights, recovery and
efficiency. Existing alpha=0.5 results can be reused as the middle condition
only if the propagated runner is shown to produce the same configuration,
seed/partition settings and evaluation procedure; a fresh alpha=0.5 rerun is
preferable for a strictly paired sweep but is not authorised by this audit.

Expected compute is approximately three times one Scenario D seed per seed,
or nine runs total; actual duration depends on Flower/Ray scheduling. Output
directories must be unique and the campaign must record the effective alpha in
each manifest. No sensitivity experiment was executed for this review.
