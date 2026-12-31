# Backend routing

The routing table in `config/agent_workflow.yaml` is the default. Change the
route only when a task card records the reason and evidence.

| Level | Primary | Fallback | Design emphasis |
| --- | --- | --- | --- |
| Level 1 | Triton-Ascend | Ascend C | Fast boundary validation and simple vector paths |
| Level 2 | Ascend C | Triton-Ascend | Reductions, indexing, tails, and synchronization |
| Level 3 | Ascend C | TileLang-Ascend | Cube/Vector layout, quantization, and workspace |
| Level 4 | Ascend C | TileLang-Ascend | Fusion boundaries, KV layout, and state pipelines |
| Level 5 | Ascend C | TileLang-Ascend | Sparse indexing, recursive state, and chunk scheduling |

`torch` remains the precision reference. `torch_npu` is a bring-up route. A
backend is native only when it has a backend-specific implementation and the
backend matrix reports `native`.

For each candidate, record the selected route, source paths, device assumptions,
layout decision, tiling decision, and the reason the fallback was not selected.
