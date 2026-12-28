---
name: cannkernelbench-task-contract
description: Freeze and validate a CANNKernelBench operator task before any implementation change. Use for task cards, hidden-case protection, shape and dtype contracts, golden references, and acceptance criteria.
license: Apache-2.0-derived
---

# CANNKernelBench task contract

This skill localizes the contract discipline from KDA's `kernel-task-contract` to
CANNKernelBench. The repository's `official-tasks` files are the authority.
Do not change a task contract during an optimization cycle.

## Required inputs

Read all four files under `official-tasks/<level>/<operator>/`:

- `desc.md` for the public behavior and constraints
- `proto.yaml` for the callable signature
- `cases.yaml` for public and holdout shapes, dtypes, and attributes
- `golden.py` for the reference oracle

Create a task card from `templates/task_card.yaml`. It must record the operator,
level, target hardware, selected backend, contract files, golden source,
tolerance source, validation commands, and immutable contract hash.

## Gate

Run the local validator before editing candidate source:

```bash
python3 .agents/skills/cannkernelbench-operator-workflow/scripts/validate_task_card.py \
  --input <task_card.yaml> --strict
```

The validator checks the operator catalog, contract paths, hardware identity,
backend routing, and optional content hash. A placeholder hash is a warning in
normal mode and an error in strict mode.

## Operating rules

- Keep public and holdout cases in the card without exposing hidden data.
- State the reference adapter separately from native Ascend coverage.
- Record tolerance provenance. Never invent a tolerance when the contract does
  not provide one.
- A failed contract gate blocks implementation promotion.
