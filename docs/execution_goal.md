# KernelBench execution goal

Status: active. The corrected goal separates implementation completion from score evidence.

## Active objective

Complete all 60 official operators across Level 1 through Level 5 in the
standalone `kernelbench/` tree with independent Ascend C, TileLang-Ascend, and
Triton-Ascend implementations. Each implementation must pass the independent
PyTorch golden comparison, receive synchronized NPU precision evidence, and go
through CANN RSI performance iterations.

The score gates are fixed as follows.

- Local score must exceed 10,000 under the current CANNBench scoring rule.
- A real CANNBench submission must return a terminal score above 8,000.
- Platform evidence must include `benchmark_version`, `target_hardware`,
  `perf_metric`, `score_weight_profile`, per-operator precision, and per-operator
  performance fields.
- A local estimate cannot replace a platform result.

The legacy CPU-to-NPU speedup report is diagnostic only. A local score counts toward the target only when every scored case has a platform baseline and hardware anchor, and the HAP calculation uses the active platform weight profile.

## Completion gates

1. The backend matrix reports every operator as implemented for Ascend C,
   TileLang-Ascend, and Triton-Ascend.
2. CPU independent-golden validation has no failure among the measured cases.
3. NPU validation covers every supported dtype and boundary shape that is not
   explicitly skipped by the controlled element cap.
4. Five-route benchmarks record synchronized latency and precision for every
   submitted operator.
5. RSI iterations retain the baseline, candidate, precision verdict, latency,
   and optimization rationale.
6. Submission archives pass static validation and contain no experiment result
   files.
7. Every queue allocation is started only after a successful queue permission,
   and is released after the experiment.

## Current baseline

The current standalone tree exports all 60 PyTorch baselines. Existing backend
metadata covers only a subset of the operators. The strict coverage command is
the authoritative next gate.

```bash
PYTHONPATH=. python3 -m kernelbench.tools.benchmarks.backend_matrix --strict
```

The goal remains active until all gates pass and the platform score exceeds
8,000.

The machine-readable thresholds are stored in `kernelbench/config/execution_goal.yaml`. The platform-aligned local scorer is `tools/rsi/score_cannbench_local.py` and requires per-case `baseline_us` and `hardware_us` anchors. The existing 9,421.243-point snapshot came from the legacy CPU/NPU speedup diagnostic, so it is below the active HAP threshold in both meaning and value. It does not provide platform score evidence.
