# AscendOpGenAgent practices adapted for CANNKernelBench

This note records the useful process ideas inspected in
`CANNBot/project/AscendOpGenAgent`. It is a local adaptation for the official
task contracts and the Ascend 910C workflow. It does not copy generated kernels
or the source repository's 910B hardware assumptions.

## Accepted adaptations

- **Triton verifier gate**. Perform an inexpensive static check before NPU work,
  then require a machine-readable all-case precision result before benchmark.
  The check is expressed in the local precision gate because CANNKernelBench
  entries expose operator functions instead of the source repository's
  `ModelNew` wrapper.
- **Numerical diagnostics**. Record MERE, MARE, denominator epsilon, shape
  equality, and NaN, Inf, and boolean checks. The task card remains the source
  of pass tolerances.
- **Per-case performance evidence**. Keep per-case latencies and valid speedups,
  plus an anomaly list. A geometric mean is a diagnostic aggregate and does not
  replace the repository's HAP and promotion rules.
- **Ordered optimization**. Use hit conditions, one lever per trial, full
  precision reruns, and measured keep or discard decisions. Split kernels only
  after a generic candidate has passed and a profile justifies the split.
- **Control-plane state**. Keep a resumable JSON state record with timeouts,
  retry limits, failure streaks, cooldown, and heartbeat freshness in the
  campaign artifact directory.

## Deliberate exclusions

- The source agent's `case-simplifier` reduction is not applied to official
  `tasks`. Exploratory reduction must operate on a copied campaign input and
  retain the complete contract and holdout references.
- TileLang is a real target backend in this repository, so it cannot be
  globally downgraded to a design-only phase. The design-only rule applies only
  to an explicit translation experiment.
- Host fallback is forbidden for native claims. Existing composite routes are
  classified as `reference_adapter`, while a module that mixes a Triton kernel
  and a reference fallback is rejected as `mixed_route`.
- Hardware-specific 910B tuning documents, remote worker or SSH defaults, and
  tool-specific interactive confirmation are not project defaults. The local
  910C device policy, task contracts, and autonomous workflow remain
  authoritative.

## Inspected source pointers

- `skills/triton/kernel-verifier/SKILL.md`
- `skills/triton/latency-optimizer/SKILL.md`
- `skills/triton/op-task-extractor/SKILL.md`
- `skills/ascendc/trace-recorder/SKILL.md`
- `autoresearch/config.yaml`
- Commits `4b42d46`, `f02dc54`, `8df1790`, `261f55f`, `0b977c6`, and `a25292b`
