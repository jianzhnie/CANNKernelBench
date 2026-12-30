---
name: candidate-evolution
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
include `tasks`, `config/hardware_910c.yaml`, and the workflow config.

## Candidate evidence

Create a manifest from `templates/candidate_manifest.yaml`. Record candidate ID,
parent reference, commit, changed paths, backend, gate artifacts, profile runs,
precision result, package result, and rollback reason when applicable.

For a tuning study, express each lever as a small patch with an expected
mechanism, run it against the same reference, and store the measured delta. Do
not accept a prose-only explanation of a speedup.

For an expensive or late-stage tuning study, use the optional lever-pricing
artifact from `operator-workflow/templates/lever_pricing.yaml`. Measure the
reference baseline, the all-on recipe, each lever added alone, and each lever
removed from the all-on recipe on the same precision-passing input set. Record
variants only when they share the same device lock and timing protocol. Price
the evidence with:

```bash
python3 tools/rsi/price_levers.py \
  --input <lever_pricing.yaml> --output <priced_levers.json>
```

The tool ranks measured marginal evidence. It does not run a benchmark or
promote a candidate. `add_one_delta_us`, `remove_penalty_us`, and the raw
timings remain auditable. The study is valid only when precision passed, the
reference and candidate used one exclusive NPU lock, and every timing uses the
same device-synchronized window. A lever-pricing study is bounded by
`execution.trial_loop.max_trials` and cannot bypass the one-lever-per-trial
policy.

Record every design change in a decision lineage. Each record has a stable
`decision_id`, `lever_id`, `depends_on` list, patch state, measured outcome, and
rollback reason when applicable. Use `PENDING` while the patch is under test,
`KEEP_PATCH` after the gates pass, `REVERT_PATCH` after a measured regression,
and `HOLD_PATCH` when the evidence is incomplete. Unknown dependencies and
duplicate decision IDs block promotion.

High-risk mechanisms are mounted one at a time. If the same unchanged bundle
fails twice, stop retrying it unchanged, split the bundle, and run an isolated
probe for one mechanism. Add a `[PLACEHOLDER: ...]` entry when a conservative
placeholder is retained. An open placeholder ledger blocks promotion. Replace
it with a `[RESTORED: ...]` record after the real mechanism is validated.

Use `execution.optimization.ordered_levers` as the search order. A trial changes
one listed lever or one coherent design decision, then reruns the contract and
precision gates before measuring. Keep a candidate only when its valid
per-case measurements meet `keep_if_speedup_at_least` and the promotion
stability and no-regression gates still pass. A failed trial remains in the
campaign evidence and is not silently folded into the next candidate.

## Trial loop and device ownership

Read `execution.trial_loop` from `config/agent_workflow.yaml` and record its
`max_trials` in the campaign and candidate manifest. A trial is a validated
candidate measurement, not a source edit. Use the configured sequence of
precision, benchmark, profile, and evidence recording for every trial.

The configured XPU-style loop is mandatory on NPU. Run the CPU contract before
device work, use the configured benchmark and profile tools, write one trial
artifact per trial, and consume the full `max_trials` budget. Do not replace a
failed tool with an Agent-authored benchmark or profiler. A trial can stop only
through the configured failure policy, while the campaign still records the
remaining budget and terminal reason.

Run all trials up to `max_trials` unless `early_stop` is explicitly enabled and
the candidate has already passed precision, repeated-run stability, and
no-regression checks. If `final_rebenchmark` is enabled, the promoted candidate
must be timed again without a cached baseline.

Allocate the NPU from `execution.npu.devices`. A benchmark and a profile share
one exclusive lock for the selected device. Use
`operator-workflow/scripts/npu_device_lock.py` for external profiler commands,
and keep the selected device, lock kind, and timeout in the evidence. Never run
two benchmark or profile processes on the same NPU.

The device lock protects measurement integrity. It does not replace candidate
isolation or the promotion gate.

Persist campaign control state in the configured `control_plane.state_file`.
Record trial number, phase, candidate ID, selected device, start and heartbeat
times, failure streak, retry count, and the last gate result. Respect the
configured evaluation timeout, smoke-test timeout, transient retry budget, and
cooldown between NPU jobs. A stale heartbeat requires an explicit resume event
and a fresh gate run before promotion.

At campaign creation, write `control_plane.resume.snapshot_file` with
`tools.rsi.candidate_evolution snapshot`. The snapshot includes the SHA256 of
all configured frozen inputs, task contracts, hardware configuration, workflow
configuration, and this skill. A resume must recompute that digest and refuse
to continue when any input or expected campaign metadata changed.

Use the same frozen-input list for creation and resume:

```bash
python3 tools/rsi/candidate_evolution.py snapshot \
  --root . \
  --output <resume_snapshot.json> \
  tasks config/hardware_910c.yaml config/agent_workflow.yaml \
  .agents/skills/candidate-evolution
python3 tools/rsi/candidate_evolution.py resume-check \
  --root . --snapshot <resume_snapshot.json>
```

Runtime caches and bytecode are excluded from the digest. Source, contract,
hardware, and workflow changes remain resume blockers.

For expensive or high-impact levers, use the optional `lever_pricing` campaign.
Keep one locked NPU for the complete pricing table and measure the same baseline
case with the lever added alone, removed from the full stack, and all enabled.
Record the device, lock ID, trial count, timing basis, and raw measurements in a
JSON artifact. The trial count cannot exceed `execution.trial_loop.max_trials`.
Use the measured add-one, remove-one, and all-on deltas to decide whether the
lever remains in the search prefix.

Use the local gates:

```bash
python3 .agents/skills/operator-workflow/scripts/promote_candidate.py \
  --candidate <candidate_manifest.yaml>
python3 .agents/skills/operator-workflow/scripts/rollback_candidate.py \
  --candidate <candidate_id> --reason '<reason>'
```

Promotion requires compile, runtime, precision, package, hardware-match,
profile, repeated-run stability, and no-regression evidence. Promotion scripts
do not edit candidate source automatically.
