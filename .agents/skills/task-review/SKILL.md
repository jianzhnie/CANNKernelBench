---
name: task-review
description: Review a CANNKernelBench task card before design or candidate implementation. Check workload coverage, entrypoint wiring, baseline fidelity, precision gates, and holdout protection without running an NPU job.
license: Apache-2.0-derived
---

# CANNKernelBench task review

This is a read-only preflight gate. It reviews the task card and the four
official contract files before an implementation worktree is created. It does
not change `tasks/`, candidate source, or Golden files, and it does not need an
Ascend device.

Run the executable review in strict mode:

```bash
python3 .agents/skills/operator-workflow/scripts/review_task_card.py \
  --input <task_card.yaml> \
  --strict \
  --output <task_review.json>
```

## Review checks

1. **Contract and route**. Reuse the task-card validator, verify the immutable
   contract hash, target hardware, operator level, and selected backend.
2. **Workload coverage**. Parse `cases.yaml`, require unique case IDs and
   concrete dtypes, attributes, value ranges, and shapes. Optional inputs may
   have a `null` shape. Report dtype, shape, non-aligned, boundary, and special
   value coverage so missing regimes are visible before coding.
3. **Entrypoint wiring**. Check that the Golden function, reference function,
   selected backend function, and card entry name agree. The selected backend
   source must exist before candidate work starts.
4. **Baseline fidelity**. Confirm that the card points to the canonical
   `kernel/torch` module and that the task Golden exposes the same public entry.
   This structural review is followed by CPU and NPU execution gates later in
   the workflow.
5. **Independent judge**. Build a read-only judge definition from `proto.yaml`,
   `cases.yaml`, `golden.py`, and the reference entry. It validates the public
   signature, output count, unique official input groups, contract digest, and
   reference wiring without importing candidate code. Calibrate the frozen
   judge against the reference before promotion and retain one row per official
   case.
6. **Precision gate readiness**. Require the CPU command, NPU validation
   command with `--validate-first`, package command, and a non-empty holdout
   policy. A missing tolerance or precision section is reported as a finding.

The review report separates errors from warnings. Strict mode fails on missing
contract evidence or broken wiring. Warnings describe coverage that needs a
human decision, such as a task with no visibly labelled boundary case.

## Workflow position

`task-review` runs after `task-contract` and before `backend_design` and
`candidate_implementation`. A failed review blocks candidate creation. The
report belongs under the campaign's `gates/` directory and is part of the
required evidence set.

Generate the independent judge artifact before candidate work:

```bash
python3 .agents/skills/operator-workflow/scripts/validate_judge.py \
  --task-card <task_card.yaml> \
  --output <gates/judge_definition.json>
```

After reference calibration, rerun with `--calibration <calibration.json>
--require-calibration`. A missing calibration or an output shape, dtype, count,
or tolerance mismatch is a hard failure.

## Evidence rules

- Keep the reviewed task card and contract hash in the same campaign.
- Do not copy hidden case data into the candidate worktree.
- Treat a warning as an explicit review item. Do not silently turn it into a
  passing claim.
- Record the reviewer command and source commit in the campaign report.
