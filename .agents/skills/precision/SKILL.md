---
name: precision
description: Design and run CPU contract, boundary, hidden-case, and NPU precision gates for CANNKernelBench operators. Use before performance promotion.
license: CANN-OSL-2.0-derived
---

# CANNKernelBench precision gates

This skill adapts CANNBot's ST design, white-box design, precision debugging, and
precision standard skills to the `tasks` oracle and local benchmark
scripts.

## Step 0 before code changes

Confirm the operator, golden source, tolerance source, fixed seed, dtype set,
shape set, and authoritative validation command. If tolerance provenance is
missing, report the missing fact instead of choosing a default.

Cover normal, aligned, non-aligned tail, minimum, large, zero, negative, and
special-value cases when the contract permits them. Record the first failing
case and machine-readable error statistics.

For a Triton-Ascend route, apply the local checklist in
`operator-workflow/references/triton-ascend-correctness.md`. It covers full
reduction coverage, neutral masked values, fp32 accumulation, stride handling,
autotune safety, and irregular boundary shapes. Run the Triton backend through
the NPU device-lock wrapper before any timing or profiling command.

For a native Triton candidate, run the static precheck configured by
`execution.verification.triton_static_precheck` before launching NPU work. The
precheck must establish that a `triton.jit` kernel exists, the public entrypoint
reaches that kernel, and the candidate does not silently replace the operator
with a PyTorch computation. Host fallback is forbidden for native precision
gates. A separate task route can be classified as non-native and reported
explicitly. With `execution.verification.forbid_host_fallback` enabled, every
native fallback is a hard failure. Record the finding and the exact source
lines in the gate artifact.

The repository runner performs this check before taking an NPU lock when the
backend and operator are explicit:

```bash
python3 .agents/skills/operator-workflow/scripts/run_npu_benchmark.py \
  --backend triton --operator <operator> --validate-first \
  --levels <level> --output <npu_precision.json>
```

For a standalone static check, use
`.agents/skills/operator-workflow/scripts/validate_triton_impl.py` with
`--module`, `--operator`, `--json`, `--strict`, and `--strict-contract`. The checker follows local
relative imports so kernels declared in `_runtime.py` are included. Explicit
reference-adapter routes are reported as `classification=reference_adapter` and
do not claim native Triton coverage. A module that launches a Triton kernel and
also calls a reference adapter is classified as `mixed_route` and fails the
native static gate.

## Gates

Run the CPU contract first:

```bash
python3 .agents/skills/operator-workflow/scripts/run_contract_gate.py \
  --operator <operator> --output <cpu_contract.json>
```

On a target device, run NPU validation before timing:

```bash
python3 .agents/skills/operator-workflow/scripts/run_npu_benchmark.py \
  --operator <operator> --validate-first --output <npu_precision.json>
```

A skipped or unavailable case is not a pass. Keep reference, candidate, seed,
tolerance, and validator version in the evidence artifact. A precision failure
blocks profiling-based promotion.

## Full-case and numerical diagnostics

When `execution.verification.all_cases_required` is enabled, run every official
case independently and retain all failures. Do not remove a failing case or
replace the task contract with a reduced sample. Benchmarking is blocked until
`benchmark_requires_precision_pass` sees a non-empty result with all cases
passed.

Report MERE and MARE as diagnostics with the task tolerance as the authoritative
pass rule. Use the configured denominator epsilon for relative-error reports.
Also check output shape, NaN and Inf positions and signs, and exact boolean
values. These diagnostics make a failure explainable without changing the
operator's declared tolerance.
