---
name: performance
description: Measure and diagnose CANNKernelBench operator performance on Ascend 910C with stable runs, profiles, and bottleneck evidence. Use for baseline, profiling, benchmark comparison, and regression analysis.
license: Apache-2.0-and-CANN-OSL-derived
---

# CANNKernelBench performance loop

This skill combines the measured-loop discipline from KDA's `kernel-profiling`
with CANNBot's Ascend performance and profiling workflows. NVIDIA-only Nsight,
SASS, and SM90/SM100 claims are excluded. The performance claim is a three-level
ladder recorded in every strict profile report.

## Design the pipeline before changing code

Write the expected stages before implementation or tuning. Include the host
tiling decision, GM to UB movement, MTE2 and MTE3 transfers, Vector or Cube
work, double-buffer slots, synchronization points, tail handling, and the
dependency chain between stages. Estimate the work per tile for each resource
and identify the longest dependency chain. This design record belongs beside
the profile under the campaign artifact directory.

The design must state one predicted bottleneck and one observation that would
disprove it. A change that cannot be tied to a stage, resource, or dependency
does not qualify as a measured lever.

## Measurement order

1. Validate the baseline integrity artifact before using a cached reference or
   architecture baseline. Keep separate baseline kinds and record the task
   contract digest, source digest, hardware and CANN identity, timing basis,
   host-bound verdict, precision artifact, capture time, and raw samples.
2. Establish a passing reference and candidate with the same inputs, output
   buffers, stream, and synchronization mode.
3. Warm up until compilation, lazy loading, allocator growth, and first-call
   setup are outside the measured region. Record the warmup count.
4. Run repeated synchronized measurements. Keep CANN, device identity,
   compiler, launch shape, input case, and iteration count fixed. Report median,
   p10, p90, standard deviation, and coefficient of variation.
5. Interleave comparable baseline and candidate measurements when possible.
   Re-run a reported win in a fresh process and retain the raw timing samples.
6. Collect `msprof` or the configured 910C profiler only after precision passes.
   Use device events and the profile timeline to separate launch, movement,
   compute, synchronization, and fallback time.
7. Classify the bound as compute, memory, synchronization, launch, or fallback.
   Change one lever or one coherent design decision at a time.
8. Repeat the same protocol and compare distributions, not a single sample.

Validate a baseline with the repository gate:

```bash
python3 .agents/skills/operator-workflow/scripts/validate_baseline.py \
  --baseline <baseline.json> \
  --task-card <task_card.yaml> \
  --hardware-config config/hardware_910c.yaml \
  --timing-basis device \
  --output <gates/baseline_integrity.json>
```

The gate rejects stale, mismatched, host-bound, precision-failing, or
under-sampled baselines. A device timing artifact must declare
`host_bound_status: device_bound` and a `host_bound_ratio` no greater than the
configured limit.

Use `run_npu_benchmark.py` for the repository benchmark and
`summarize_profile.py --strict` to validate profile schema. Unknown metrics are
`null`. They are never zero. Every profile includes hardware identity, CANN
version, candidate commit, input case, warmup count, iteration count, and tool
versions.

Report latency and speedup per case. A campaign-level geometric mean is useful
for comparison only when every included speedup is finite and strictly
positive. Keep NaN, Inf, zero, negative, and missing values in an anomaly list
and exclude them from the geometric mean. The per-case records remain the
source of truth for diagnosing a regression. Reuse a baseline only after its
precision result is present and all cases passed.

## Find overlap and the critical path

Measure a movement or compute stage alone and beside its proposed overlap
partner under the same launch configuration. A combined time near the slower
alone time indicates overlap. A combined time near the sum indicates
serialization. An intermediate result needs a contention explanation.

For a suspected critical stage, use a test-only delay or a controlled extra
iteration at one pipeline point. Sweep at least three delay values and compare
the change in total kernel time. A slope near one means the stage is exposed on
the critical path. A flat slope means the stage has hidden slack. Run the
perturbation after precision validation and keep the injected variant outside
the promoted implementation.

## Theoretical, reachable, and current performance

Every strict profile must include `performance_ladder` as defined in
`operator-workflow/templates/profile_report.yaml`.

- **Theoretical limit** is the latency lower bound from compulsory work and a
  measured 910C ceiling. Use the maximum of the measured compute, memory,
  synchronization, and launch floors that the operator cannot avoid. A
  datasheet peak alone is not evidence.
- **Reachable limit** is the theoretical limit plus structural costs that the
  implementation must pay on this hardware, such as tile tails, UB movement,
  queue setup, synchronization, output writes, residency limits, and measured
  launch overhead. Each cost needs a profile, microbenchmark, or controlled
  variant in `evidence_files`.
- **Current performance** is the candidate's stable synchronized latency under
  the target case. It must reference the candidate and the raw or summarized
  timing evidence.

Latency values follow `theoretical <= reachable <= current`. The report also
lists `current_minus_reachable_us` and attributes that gap to named causes. A
claim can close in either of two ways. The measured efficiency
`theoretical_latency_us / current_latency_us` reaches the campaign threshold,
or every remaining gap is attributed to a measured unavoidable cost and
alternative structures were tested. A difference below the timing noise floor
is recorded as a stop decision rather than as a speedup.

## Evidence and promotion

The ladder is a diagnosis artifact, not a replacement for precision or package
gates. A profile without the ladder, raw timing evidence, or hardware identity
fails strict validation. A performance gain without precision, regression,
ladder, and repeated-run evidence cannot be promoted.

## Configured trial loop

Read `execution.trial_loop` from `config/agent_workflow.yaml` before starting a
tuning campaign. `max_trials` is the hard per-campaign trial budget.

For every trial, use the same sequence:

1. Validate the candidate against the task contract and NPU precision gate.
2. Benchmark the candidate and its reference with the same inputs.
3. Record the trial number, strategy, selected NPU, warmup, iterations, and raw
   timing evidence.
4. Run the profiler after `profile_after_trial` when the trial passed precision.
5. Compare distributions and choose the next branch from measured evidence.

When `final_rebenchmark` is enabled, run the selected candidate again without a
cached baseline after finalization. The default `early_stop: false` means the
campaign consumes the configured trial budget. An early stop is valid only when
the workflow explicitly enables it and the candidate already passes all
precision, stability, and no-regression gates.

The ordered optimization policy in `execution.optimization` is a checklist.
Load a lever's reference only after its hit condition is observed. Change one
lever per trial, rerun the full precision gate, and retain the change only when
the measured result meets the configured keep threshold without a regression.
Kernel splitting is considered after the generic candidate has passed its
contract and precision gates and profile evidence shows that a split is useful.

## NPU device allocation and locking

Select devices from `execution.npu.devices`. The allocator may choose `auto`,
or a caller may request one listed device. Every benchmark and profile process
must hold the same exclusive per-device lock. This prevents a profile from
overlapping a benchmark and changing the timing distribution.

Use the repository wrapper for an external profiler:

```bash
python3 .agents/skills/operator-workflow/scripts/npu_device_lock.py \
  --device auto --kind profile -- msprof ...
```

The wrapper exports `CANNKB_NPU_DEVICE` and `ASCEND_DEVICE_ID`, and replaces a
`{device}` token in the child command. A lock timeout is a failed measurement,
not permission to run without serialization. Keep the selected device in the
profile and candidate manifest.
