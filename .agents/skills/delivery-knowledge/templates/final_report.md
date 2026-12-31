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

### Performance ladder

| Level | Latency us | Basis | Evidence |
| --- | ---: | --- | --- |
| Theoretical | 0.0 | `<measured compulsory-work floor and 910C ceiling>` | `<path>` |
| Reachable | 0.0 | `<unavoidable measured structural costs>` | `<path>` |
| Current | 0.0 | `<stable synchronized candidate timing>` | `<path>` |

- Current minus reachable us: `0.0`
- Gap attribution: `<named measured causes>`
- Stop status: `open / closed_by_evidence / decision / noise_floor`
- Stop reason: `<next measurement or evidence-based decision>`

## Decision

- State: `PROMOTED` / `DISCARDED`
- Reason: `<evidence-based decision>`
- Rollback path: `<commit or artifact>`

## Reusable knowledge

- Bottleneck: `<mte2|mte3|vector|cube|sync|launch|unknown>`
- Recipe: `<what to try next>`
- Preconditions: `<shape/dtype/layout>`
- Failure boundary: `<where the recipe stops helping>`
