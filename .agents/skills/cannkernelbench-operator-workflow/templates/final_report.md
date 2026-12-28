# <operator> 910C RSI report

## Scope

- Campaign: `<campaign_id>`
- Target hardware: `Ascend910C` / `910c`
- CANN: `<version>`
- Backend: `<backend>`
- Baseline commit: `<sha>`
- Candidate commit: `<sha>`

## Gates

| Gate | Result | Evidence |
| --- | --- | --- |
| Environment | PASS / FAIL | `<path>` |
| CPU contract | PASS / FAIL / SKIP | `<path>` |
| NPU precision | PASS / FAIL | `<path>` |
| Profile schema | PASS / FAIL | `<path>` |
| Performance stability | PASS / FAIL | `<path>` |
| Package | PASS / FAIL | `<path>` |

## Performance

| Case | Baseline median us | Candidate median us | CV | Speedup | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| `<case>` | 0.0 | 0.0 | 0.00 | 0.00 | PASS |

## Decision

- State: `PROMOTED` / `DISCARDED`
- Reason: `<evidence-based decision>`
- Rollback path: `<commit or artifact>`

## Reusable knowledge

- Bottleneck: `<mte2|mte3|vector|cube|sync|launch|unknown>`
- Recipe: `<what to try next>`
- Preconditions: `<shape/dtype/layout>`
- Failure boundary: `<where the recipe stops helping>`
