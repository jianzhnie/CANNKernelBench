---
name: cannkernelbench-precision
description: Design and run CPU contract, boundary, hidden-case, and NPU precision gates for CANNKernelBench operators. Use before performance promotion.
license: CANN-OSL-2.0-derived
---

# CANNKernelBench precision gates

This skill adapts CANNBot's ST design, white-box design, precision debugging, and
precision standard skills to the `official-tasks` oracle and local benchmark
scripts.

## Step 0 before code changes

Confirm the operator, golden source, tolerance source, fixed seed, dtype set,
shape set, and authoritative validation command. If tolerance provenance is
missing, report the missing fact instead of choosing a default.

Cover normal, aligned, non-aligned tail, minimum, large, zero, negative, and
special-value cases when the contract permits them. Record the first failing
case and machine-readable error statistics.

## Gates

Run the CPU contract first:

```bash
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/run_contract_gate.py \
  --operator <operator> --output <cpu_contract.json>
```

On a target device, run NPU validation before timing:

```bash
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/run_npu_benchmark.py \
  --operator <operator> --validate-first --output <npu_precision.json>
```

A skipped or unavailable case is not a pass. Keep reference, candidate, seed,
tolerance, and validator version in the evidence artifact. A precision failure
blocks profiling-based promotion.
