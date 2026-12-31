---
name: backend-ascendc-910c
description: 面向 Ascend 910C 的 Ascend C 后端实现、API 选型、跨代迁移、代码检视、编译、运行和证据规范。
license: CANN-OSL-2.0-derived
---

# Ascend C 910C 后端

API 选型由独立的
[`ascendc-api-best-practices`](../ascendc-api-best-practices/SKILL.md) 负责，代码检视由
[`ascendc-code-review`](../ascendc-code-review/SKILL.md) 负责。本 Skill 只保留后端实现、
编译和运行所需的跨代迁移与 Tensor API 参考，相关文件是
[`ascendc-cross-gen-migration.md`](references/ascendc-cross-gen-migration.md) 和
[`ascendc-tensor-api.md`](references/ascendc-tensor-api.md)。
API 文档和示例优先通过 `ascendc-docs-search` 的本地检索入口查找，不能凭记忆假设
当前 CANN 版本的函数签名或对齐限制。
涉及 API 参数、架构限制或旧代码迁移时必须先读对应参考，并把版本和证据写入
campaign artifact。

## 适用范围

仅用于 `kernel/ascendc`。负责 Host Tiling、Device Kernel、GM/UB、MTE2/MTE3、Vector/Cube、尾块和同步。

## 执行要求

- 使用项目 CANN 和 `bisheng` 路径编译，记录命令、CANN、编译器、SoC 和 commit。
- 先核对 API 头文件、参数单位、对齐、dtype、repeatTime、同步和架构限制，再写 Device Kernel。
- GM/UB 搬运优先使用经过核验的 `DataCopyPad` Ext 参数，连续严格 32B 对齐时才使用 `DataCopy` 快路径。
- 使用 `TQue` 时保持 `EnQue/DeQue` 成对。手动事件必须保持 `SetFlag/WaitFlag` 成对，跨 pipe 依赖不能只靠单 pipe barrier。
- 归约、广播和混合精度路径记录有效长度、对齐长度、临时 buffer 类型和累加 dtype。Vector API 的 `repeatTime` 若为 `uint8_t`，每批不超过 255。
- 生产代码禁止逐元素 GM `GetValue/SetValue`、设备侧标准库数学函数和动态内存。调试单点访问必须隔离并在候选晋升前移除。
- 目标从其他 DAV 代际迁移时，先完成架构判定和 API 差异表。不能把 DAV_3510/A5 专属接口或性能结论直接套到 910C。
- 代码检视调用独立的 `ascendc-code-review`，本 Skill 只消费其报告，不重复维护审查规则。
- 性能前验证对齐、尾块、边界、零尺寸和所有任务 dtype。
- 记录 Tiling、核间切分、buffer、队列和同步点。
- host 实现只能作为 reference 或 bring-up，不能通过原生 Ascend C 晋升。
- 保持 SDK 只读，不引入 A5/950 或 CUDA 假设。

## 边界

产出放在 campaign artifact。该 Skill 不修改任务契约、PyTorch reference 或其他 backend，也不把 API 计划或代码审查结果复制到自己的参考目录。
