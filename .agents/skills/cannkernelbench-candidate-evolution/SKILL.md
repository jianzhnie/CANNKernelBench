---
name: cannkernelbench-candidate-evolution
description: Run isolated candidates, compare measured levers, preserve evidence, and promote or roll back CANNKernelBench optimizations. Use for RSI loops and parallel candidate work.
license: Apache-2.0-derived
---

# CANNKernelBench candidate evolution

This skill adapts ForgeKernel's milestone, reference promotion, and lever pricing
ideas together with KDA's isolated Judge pattern. The reference is promoted only
when the local gates and evidence policy pass.

## Candidate lifecycle

`created -> contract_passed -> implemented -> cpu_passed -> npu_passed -> profiled -> promoted`

A failed candidate moves to `rejected` or `rolled_back` while retaining its
artifacts. One candidate uses one isolated worktree and branch. Frozen inputs
include `official-tasks`, `config/hardware_910c.yaml`, and the workflow config.

## Candidate evidence

Create a manifest from `templates/candidate_manifest.yaml`. Record candidate ID,
parent reference, commit, changed paths, backend, gate artifacts, profile runs,
precision result, package result, and rollback reason when applicable.

For a tuning study, express each lever as a small patch with an expected
mechanism, run it against the same reference, and store the measured delta. Do
not accept a prose-only explanation of a speedup.

Use the local gates:

```bash
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/promote_candidate.py \
  --candidate <candidate_manifest.yaml>
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/rollback_candidate.py \
  --candidate <candidate_id> --reason '<reason>'
```

Promotion requires compile, runtime, precision, package, hardware-match,
profile, repeated-run stability, and no-regression evidence. Promotion scripts
do not edit candidate source automatically.
