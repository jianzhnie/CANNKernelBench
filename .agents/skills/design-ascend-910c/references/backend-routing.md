# 后端路由

`config/agent_workflow.yaml` 中的路由表是默认选择。只有任务卡记录原因和证据后，才能改变路由。

| Level | 主后端 | 备用后端 | 设计重点 |
| --- | --- | --- | --- |
| Level 1 | Triton-Ascend | Ascend C | 快速边界验证和简单向量路径 |
| Level 2 | Ascend C | Triton-Ascend | 归约、索引、尾块和同步 |
| Level 3 | Ascend C | TileLang-Ascend | Cube/Vector 布局、量化和 workspace |
| Level 4 | Ascend C | TileLang-Ascend | 融合边界、KV 布局和状态流水 |
| Level 5 | Ascend C | TileLang-Ascend | 稀疏索引、递归状态和 chunk 调度 |

`torch` 仍然是精度参考。reference adapter 只能用于已声明的对拍或 bring-up，不能作为 native 性能结论。只有具备后端专属实现且 backend matrix 报告为 `native` 时，后端才算原生实现。

每个候选都要记录选定路由、源码路径、设备假设、布局决定、Tiling 决定，以及没有选择备用后端的原因。
