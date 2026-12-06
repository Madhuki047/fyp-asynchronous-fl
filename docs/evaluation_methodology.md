# Stage 1–2 evaluation checkpoint

This document records the isolated evaluation work added during the frozen-core
review. The active CNN, Flower applications, aggregation rule, dashboard and
existing result artefacts were not changed.

## Stage 1 audit findings

The official PneumoniaMNIST archive currently contains 4,708 training images,
524 validation images and 624 test images. The exact-image audit hashes the raw
contiguous image bytes with SHA-256 and does not include labels in the image
identity. The current audit reports:

| Check | Result |
|---|---:|
| Training duplicates within official split | 18 |
| Validation duplicates within official split | 0 |
| Test duplicates within official split | 3 |
| Training/validation duplicates | 8 |
| Training/test duplicates | 0 |
| Validation/test duplicates | 0 |

These duplicate images are reported, not removed. The official splits remain
unchanged. Cross-split duplicates mean that a strict image-uniqueness
interpretation of generalisation is not available for the current archive;
there is no evidence here of label leakage because this audit only establishes
pixel identity. Predictive results must therefore be described as performance
on the official MedMNIST splits, with this limitation disclosed.

The existing integrity tests still cover partition completeness, client
non-overlap, deterministic reproduction and separation of the official train,
validation and test splits. The new audit is complementary: it checks exact
pixel duplicates without changing those splits.

## Stage 2 evaluation artefacts

The new [recorded-run utility](../src/evaluation/recorded_runs.py) reads
completed JSONL events and manifests only. It computes per-run accepted update
counts, final validation metrics, staleness, interpolation weights, local
computation duration, estimated communication bytes, buffering and recovery
latency. It does not import or execute the Flower server/client applications.

Equal-time comparisons use the last recorded accepted update at or before the
requested elapsed time; they do not interpolate or fabricate observations.
Equal-accepted-update comparisons are marked eligible only when every included
run reaches the requested count. This prevents a failed or short run from being
silently compared at an unavailable update count.

The current seed-2026 pilot summary contains complete 30-update runs for A–D.
The output is preliminary because it contains one training seed per scenario
and the pilots use validation-only evaluation. Scenario C reports recovery
latencies, while D reports both recovery and one buffered update in its saved
manifest. Estimated communication volume is tensor payload size only; it does
not represent a physical network measurement.

## Reproduction commands

Run the isolated unit tests:

```bash
./.venv/bin/python -m pytest -q tests/test_recorded_evaluation.py
```

Create a new evaluation directory from the existing artefacts. The output
directory must not already exist:

```bash
./.venv/bin/python experiments/summarise_recorded_runs.py \
  --output-dir results/evaluation_stage2_checkpoint \
  --equal-updates 10 20 30 \
  --equal-times 10 20 30
```

Audit exact image duplicates without modifying the dataset:

```bash
./.venv/bin/python experiments/audit_pneumonia_duplicates.py \
  --output results/evaluation_stage2_checkpoint/pneumonia_exact_duplicates.json
```

Formal repeated experiments, test evaluation and statistical analysis remain
outside this checkpoint.

