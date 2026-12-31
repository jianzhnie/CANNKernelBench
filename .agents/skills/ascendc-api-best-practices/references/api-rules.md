# Ascend C API 使用最佳实践

## 适用范围

这是 `backend-ascendc-910c` 的本地 API 参考，服务于
`kernel/ascendc` 的 Host Tiling、Device Kernel、GM/UB、Vector/Cube 和同步实现。
它是对 CANNBot `ascendc-api-best-practices` 的 910C 摘要，不替代当前 CANN
SDK 的头文件和 API 文档。

每次采用一个 API 前，先记录以下证据。

```text
api_name=...
header_or_doc=...
target_hardware=910c
soc=Ascend910C
cann=...
arch_token=...
compile_smoke=...
precision_case=...
```

`arch_token` 必须来自环境检查、构建输出或已核验的 `npu-arch` 映射。不能根据
芯片名称猜测架构，也不能把 A5/950 的结论直接用于 910C。

## 使用顺序

1. 先读任务契约和 `config/hardware_910c.yaml`。
2. 按数据通路选择 API，核对当前 CANN 头文件中的签名、字段类型、单位和限制。
3. 在目标工具链中做最小编译验证，再进入完整实现。
4. 先通过 CPU 对拍和边界精度门禁，再做 NPU benchmark 或 profile。
5. 将 API 版本、编译命令、精度测例和硬件证据写入 campaign artifact。

## 数据搬运

### GM 与 UB

| 场景 | 选择 | 硬约束 |
| --- | --- | --- |
| 已确认严格 32 字节对齐且连续 | `DataCopy(..., count)` | `count * sizeof(T)` 必须是 32B 的整数倍，非整数倍可能静默向下截断 |
| 非对齐或对齐状态未知 | `DataCopyPad` | 优先 `DataCopyExtParams` 和 `DataCopyPadExtParams<T>` |
| 多行且能用二维描述 | 一次 `DataCopy`/`DataCopyPad` | 用 `blockCount` 和 stride，避免逐行发起 DMA |
| UB 内纯搬运 | 依照当前头文件选择 `DataCopy` 或 `Copy` | `Copy` 的 count 形态有架构限制，未验证前不能使用 |

`DataCopyPad` 的 UB 起始地址仍需 32B 对齐。`DataCopyPad` 中 GM 一侧的 stride
按字节解释，UB 一侧按 32B DataBlock 解释。普通 `DataCopyParams` 的
`srcGap`/`dstGap` 两侧都按 32B 解释，语义是上一段尾到下一段头的间隙，不是
数组的头到头 pitch。不要把这两套单位互换。

生产代码禁止使用 `GlobalTensor::GetValue()` 和 `GlobalTensor::SetValue()` 做逐
元素 GM 访问。应先批量搬入 UB，再使用向量 API。调试时的单点读取必须留在
明确标记的诊断分支中，不能进入晋升候选。

### 32B 和尾块

- FP16/BF16 每 16 个元素构成 32B，FP32/INT32 每 8 个元素构成 32B，FP8 每 32 个元素构成 32B。
- 每个 tile 需要同时记录有效长度和对齐长度。UB 的行起点按对齐后的 pitch 计算。
- 尾块使用 `DataCopyPad` 或显式 padding。输出只写回有效长度，padding 区域不能泄漏到结果。
- 需要二维搬运时优先合并为一次 DMA。若实际 CANN 版本存在 blockCount 上限，必须以头文件或真机测例确认并在 Tiling 中分批。

## Buffer 和流水线

| 需求 | 推荐 |
| --- | --- |
| MTE2/MTE3 搬运并与 Vector 重叠 | `TQue<VECIN/VECOUT>` |
| 纯 Vector 临时空间 | `TBuf<VECCALC>` |
| 双缓冲 | `InitBuffer(que, 2, size)`，并核对 UB 预算 |

标准顺序是 `CopyIn -> EnQue -> DeQue -> Compute -> EnQue -> DeQue -> CopyOut`。
`DataCopy` 和 `DataCopyPad` 是异步搬运，不能在发起后直接消费目标 UB。

手动事件流水必须满足以下条件。

- `SetFlag` 和 `WaitFlag` 使用同一个 event ID，并在同一条迭代路径配对。
- 循环尾部要消费已经发出的事件，不能出现多余的 Set 或 Wait。
- 跨 pipe 依赖使用事件同步，单独的 `PipeBarrier<PIPE_V>` 不能替代 MTE2/V 或 V/MTE3 的跨 pipe 同步。
- `PipeBarrier<PIPE_ALL>` 只用于诊断或确有必要的顺序点，不能用来掩盖错误的队列生命周期。

## Vector、算术和重复次数

- 先确认函数原型中 `repeatTime` 的实际类型。它是 `uint8_t` 时最大值为 255。
- Host Tiling 将每批行数限制在 255 以内，或在 Device Kernel 中分批处理。不能把 256 直接转换成 `uint8_t`。
- `Add`、`Sub`、`Mul`、`Div`、`Exp`、`Log`、`Sqrt`、`Muls`、`Adds` 等带重复次数的 API 都要做同样检查。
- 设备代码禁止依赖 `std::sqrt`、`std::exp`、`std::log` 等标准库计算函数，使用已核验的 Ascend C 向量 API 或基础操作。
- Buffer 大小、循环上限、对齐粒度和 block 计数优先使用 `constexpr`，避免运行期常量影响 Tiling 和边界检查。

## 精度转换和累加

| 转换 | RoundMode |
| --- | --- |
| half/BF16 到 float | `CAST_NONE` |
| float 到 half/BF16 | `CAST_ROUND` |

对 FP16/BF16 输入的归约、指数、归一化和长链累加，优先规划 FP32 中间结果。记录
输入 dtype、累加 dtype、输出转换点和误差阈值。不要用放宽阈值替代正确的 Cast
链路。低精度输出只在契约要求时执行回转，并用全量 cases 验证。

## Reduce 和广播

- Level 2 `ReduceMax/ReduceSum/ReduceMin` 处理从起始地址开始的连续元素，不能把它当成任意 axis 的隐式归约。
- 逐行归约时，`rowOffset` 使用对齐后的行 pitch，`count` 使用有效元素数。
- `tmpBuffer` 的元素类型必须与参与归约的类型匹配，`dst` 和临时 buffer 不能重叠。
- Pattern 归约要确认目标架构支持、shape 的 32B 对齐和临时空间要求。非对齐行优先使用 Level 2 或先 padding。
- 归约结果读取为一个标量且不在热点循环中时，可以保留低频 `LocalTensor::GetValue(0)`。按通道索引在主循环中反复 `GetValue/SetValue` 属于标量访问反模式，应改为批量搬入和向量广播。
- 广播复用同一行时核对 `BinaryRepeatParams` 的 stride 语义，并按 repeat 上限分批。

## Cube、布局和高阶 API

- `ND2NZ`、`NZ2ND`、`LoadData`、`Fixpipe` 的 stride 单位各不相同，必须分别查当前 CANN 文档，不能套用 GM↔UB 的 32B gap 规则。
- `LoadData2D`、`DataCopyCO12DstParams`、`MatmulConfig` 和 `IterateAll` 的字段、写回路径以及 AIC/AIV 守卫要以目标 SDK 的声明和最小编译为准。
- L0C 回写时先确定输出是 NZ 还是 ND，再填写 `srcStride`、`dstStride` 和格式参数。结果写回路径必须在 AIC 分支实际执行。
- 高阶 MatMul 只能在已确认的平台和 CANN 版本使用。若 API 只在特定 DAV 代际开放，必须在设计记录中写出平台门禁，并提供已验证的替代实现。

## 同步、原子和 Host Runtime

### 跨核同步

`CrossCoreSetFlag` 和 `CrossCoreWaitFlag` 必须由生产者和消费者成对使用，核间
同步的 flag、pipe 和 mode 参数要记录在 Tiling 设计中。需要所有 block 完成时，不能
用只保证本 block 的等待替代全局同步。

### DMA 原子

只有在多个核或 rank 写同一个 GM 地址且语义确实是累加、最大或最小时才启用
`SetAtomicAdd/Max/Min<T>()`。启用前初始化目标 GM，启用后覆盖的所有 GM 写入都受
影响，完成后必须调用 `DisableDmaAtomic()`。FP8 原子支持不能假设存在，先查当前
头文件和 dtype 约束。需要确定性浮点顺序时，应使用单写者或显式归约。

### Host 侧

- Host 先 `aclrtSetDevice`，再调用 `aclrtGetDeviceInfo` 查询核数。
- Vector、Cube 和混合算子使用与数据通路相符的设备属性，不能写死 block 数。
- Host 文件不包含 `kernel_operator.h`。Device Kernel 才包含设备侧头文件。
- 资源释放顺序、错误码和设备身份写入运行证据。

## 910C 平台边界

以下能力在上游资料中标为 DAV_3510/A5/950 专属，910C 默认禁止。只有当前
devkit 头文件、编译目标和真机验证同时证明可用时，才能写入候选设计。

- `NDDMA` 以及依赖 `__NPU_ARCH__ == 3510` 的 `Copy` count 形态。
- `LoadData2DParamsV2`、`LoadData2DMxParams`、RegBase/DIST_BRC 和 `FixpipeParamsArch3510`。
- 任何只在 Ascend 950、DAV_3510 或 A5 文档中出现的字段和同步模式。

910C 也不能自动继承旧 A2/910B 的性能数字。API 可编译不等于行为、精度和性能
已验证，必须补充对应的 910C 证据。

## 提交前 API 门禁

- [ ] API 签名、参数单位、dtype 和架构限制来自当前 devkit 或编译证据。
- [ ] DataCopy 对齐、DataCopyPad、stride、尾块和 UB 起始地址已覆盖。
- [ ] TBuf/TQue 生命周期、EnQue/DeQue 或事件同步已成对检查。
- [ ] repeatTime、归约临时空间和累加 dtype 已检查。
- [ ] 生产代码没有 GM 标量 GetValue/SetValue、标准库数学函数或动态分配。
- [ ] Host/Device 头文件边界和设备核数查询顺序正确。
- [ ] 910C 禁止项没有进入代码、Tiling 或 profile 结论。
- [ ] CPU、NPU 精度和设备性能证据已绑定 commit、CANN、SoC、测例和命令。

## 来源和适配说明

内容来源于 CANNBot Skills 的 `ops/ascendc-api-best-practices`，检查版本采用
仓库现有来源记录 `9adcfea34c938203c4aad91b3ce89e4c346344f6`。本文件只保留
适用于 CANNKernelBench 910C 工作流的规则，平台专属示例和未验证的上游性能数字
没有作为本地结论使用。
