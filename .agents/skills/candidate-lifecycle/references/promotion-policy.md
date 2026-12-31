# Candidate promotion policy

Promotion is an evidence decision. It does not modify source files implicitly.

## Required gates

- compile, runtime, precision, and package gates are true
- target hardware matches `Ascend910C` and `910c`
- at least three independent timing runs are available
- coefficient of variation is at most `0.05`
- no required workload regresses
- at least one validated profile report is attached
- candidate commit and artifact paths are recorded

The candidate report should separate correctness, stability, and performance
scores. Use median latency and p10/p90 spread instead of a single best sample.

## State transitions

```text
GENERATED -> COMPILE_PASS -> PRECISION_PASS -> PERFORMANCE_PASS -> PROMOTED
     |             |               |                  |
     v             v               v                  v
DISCARDED      DISCARDED       DISCARDED          DISCARDED
```

`promote_candidate.py` writes a decision record and `PROMOTED` marker. It does
not copy code into a reference directory. A maintainer can then review the
commit and merge or cherry-pick it. `rollback_candidate.py` records a discard
without deleting evidence.
