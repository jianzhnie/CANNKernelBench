# Ascend C 跨代迁移参考

## 适用范围

这是 `backend-ascendc-910c` 对 CANNBot `ascendc-cross-gen-migration` 的本地化
入口。它用于把已有 Ascend C 实现迁入 CANNKernelBench 的 910C 目标，并约束
API、构建、精度和性能证据。它不是一个可以绕过任务契约的通用迁移器。

## 迁移判定

迁移开始前必须把源平台和目标平台写入 campaign。平台值来自环境检查、构建输出
和 `config/hardware_910c.yaml`，不能仅凭产品名称推断。

| 情况 | 处理 |
| --- | --- |
| 源、目标架构相同 | 仍需做 API/编译/精度回归，不能把“同代”当作证据 |
| 源代码来自 950/DAV_3510/A5，目标是 910C | 执行降级迁移，移除目标不支持的接口和数据通路，重新设计 Tiling |
| 源架构或目标架构未知 | 停止代码改造，先完成架构映射和环境门禁 |
| 目标不是 910C | 不使用本地 910C 结论，改用目标平台专用 Skill 和独立 campaign，并输出 `UNSUPPORTED` |

源平台和目标平台组合不在已核验路线中时，不能套用另一条路线的差异清单。每条
差异都要落到 API 文档、头文件、编译输出或真机测例。

## 分阶段流程

### 0. 环境和身份

- 运行 `environment-ascend-910c`，确认 SoC、CANN、编译器、Python、驱动和 profile 工具。
- 记录源代码版本、目标 commit、`arch_token`、构建命令和实际设备。
- 在没有 `[GATE-0]` 环境证据前，不编译、不运行迁移代码。

### 1. 契约和差异评估

- 阅读目标任务的 `desc.md`、`proto.yaml`、`cases.yaml` 和 `golden.py`。
- 对比源实现和 910C 入口的函数签名、返回结构、dtype、shape、布局、设备行为和边界。
- 建立 API 差异表，至少覆盖数据搬运、布局转换、Vector/Cube、同步、原子、精度和 Host Runtime。
- 标记每一条变更的来源和验证状态。未知字段保持 `UNKNOWN`，不能填入猜测值。

### 2. 实现改造

- 先固定 `kernel/torch` reference 行为，再修改 `kernel/ascendc`。
- 对每个 A5/950 专属接口选择 910C 已核验的替代路径，或明确将该分支标记为不可用。
- 保持任务入口和返回结构不变。不能用 host fallback 掩盖设备实现缺失。
- 迁移 Host Tiling 时重新计算对齐、UB、block 数、repeat 上限、workspace 和同步点。

### 3. 编译和安装

- 使用项目约定的 CANN 环境和 `bisheng` 编译，记录完整命令、SoC、CANN 和 commit。
- 先做最小 API smoke，再做任务级构建。编译通过只表示语法和符号可用，不表示行为正确。
- 检查是否错误链接了旧架构库，是否残留 A5/DAV_3510 编译选项，是否加载了错误的 kernel 二进制。

### 4. 精度验证

- 先执行 CPU contract gate，再执行目标 910C 的全量 cases。
- 覆盖 dtype、非对齐、尾块、零尺寸、最小/最大 shape、NaN/Inf 和特殊边界。
- 记录 MERE、MARE、shape、dtype、特殊值和失败样本。出现失败时先分类根因，不得放宽阈值或删除测例。
- 任何“平台限制”都需要 API 证据和用户可复核的根因记录。

### 5. 性能验证

- 只有精度全通过后才能 benchmark。
- baseline 和候选必须使用同一硬件、CANN、预热、同步、测例集合和设备锁。
- 首轮采集 profile，确认候选确实加载了迁移后的二进制，并记录 MTE、Vector、Cube、UB 和同步等待证据。
- 重新 benchmark 时沿用同一 commit 和设备条件，不能用跨架构或 host 时间替代设备证据。

### 6. 交付和知识沉淀

迁移报告至少包含：

- 源/目标架构、SoC、CANN、编译器和 commit。
- API 差异表、替代方案、未支持项和证据路径。
- 编译、安装、精度、benchmark、profile 的命令和结果。
- 失败拆包、回滚、候选 lineage、停止原因和可复用知识卡。

## 910C 重点差异检查

| 类别 | 迁移检查 |
| --- | --- |
| 数据搬运 | 重新核对 DataCopy/DataCopyPad 的 32B 对齐、stride 单位和尾块行为 |
| Layout/Cube | 重新核对 ND2NZ、LoadData、Fixpipe 字段单位和 AIC/AIV 执行守卫 |
| Vector | 重新核对 repeatTime 类型和 255 上限，重新计算广播 stride |
| Precision | 重新核对 Cast RoundMode、累加 dtype、FTZ/subnormal 语义和误差阈值 |
| Sync | 重新配对 EnQue/DeQue、SetFlag/WaitFlag、CrossCore flag 和全局同步 |
| Atomic | 重新核对 dtype 支持、GM 初始化、作用域和 `DisableDmaAtomic()` |
| Host | 重新核对 `aclrtSetDevice` 顺序、核数属性、tiling 字段和错误处理 |
| Build | 清除目标不支持的 `--soc`、`__NPU_ARCH__`、RegBase 和 A5 专属 include |

## 禁止的迁移捷径

- 只改编译目标，不检查 API 参数单位和数据布局。
- 用编译成功代替精度或真机运行证据。
- 用 CPU 或 host fallback 代替 910C Ascend C 实现。
- 把 DAV_3510/A5 的 `NDDMA`、RegBase、`LoadData2DParamsV2`、`LoadData2DMxParams`、`FixpipeParamsArch3510` 直接带入 910C。
- 复用另一条架构路线的阈值、核映射、MIX 比例或性能数字。
- 修改任务契约、Golden 或公开测例来隐藏迁移失败。

## 来源和适配说明

内容来源于 CANNBot Skills 的 `ops/ascendc-cross-gen-migration`，检查版本采用
仓库现有来源记录 `9adcfea34c938203c4aad91b3ce89e4c346344f6`。上游的多架构路由、
外部 devkit 目录和阶段 Gate 被压缩成 CANNKernelBench 的 910C 工作流。具体 API
差异仍以当前 CANN devkit 和目标硬件证据为准。
