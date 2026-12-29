# Task contract

`official-tasks/<level>/<operator>/` is the immutable input for a campaign.
Read these files before designing or editing an implementation.

| File | Contract responsibility |
| --- | --- |
| `desc.md` | Operator semantics and constraints |
| `proto.yaml` | Function signature, inputs, outputs, attributes, and dtypes |
| `cases.yaml` | Public cases, value ranges, shapes, and case metadata |
| `golden.py` | Independent reference used by contract validation |

Create a task card with these fields before implementation.

- `operator`, `level`, and `target_hardware`
- contract file paths and a content hash
- selected backend and fallback route
- precision and performance commands
- holdout policy and artifact directory

A task card can describe an experiment, but it never replaces the official
contract. Keep hidden or holdout cases outside the candidate source tree.
