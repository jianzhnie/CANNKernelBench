---
name: cannkernelbench-performance
description: Measure and diagnose CANNKernelBench operator performance on Ascend 910C with stable runs, profiles, and bottleneck evidence. Use for baseline, profiling, benchmark comparison, and regression analysis.
license: Apache-2.0-and-CANN-OSL-derived
---

# CANNKernelBench performance loop

This skill combines the measured-loop discipline from KDA's `kernel-profiling`
with CANNBot's Ascend performance and profiling workflows. NVIDIA-only Nsight,
SASS, and SM90/SM100 claims are excluded.

## Measurement order

1. Establish a passing reference and candidate with the same inputs.
2. Warm up, run repeated measurements, and keep the timing protocol fixed.
3. Collect `msprof` or the configured 910C profiler only after precision passes.
4. Classify the bound as compute, memory, synchronization, launch, or fallback.
5. Change one lever or one coherent design decision at a time.
6. Repeat the same protocol and compare distributions, not a single sample.

Use `run_npu_benchmark.py` for the repository benchmark and
`summarize_profile.py --strict` to validate profile schema. Unknown metrics are
`null`. They are never zero. Every profile includes hardware identity, CANN
version, candidate commit, input case, warmup count, iteration count, and tool
versions.

A performance gain without precision and regression evidence cannot be promoted.
