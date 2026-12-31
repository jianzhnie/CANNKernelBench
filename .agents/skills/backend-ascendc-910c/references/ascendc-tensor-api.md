# Ascend C Tensor API 参考

## 适用范围

这是 `backend-ascendc-910c` 对 CANNBot `ascendc-tensor-api-best-practice` 的
910C 摘要。上游材料主要面向 Ascend 950/DAV_3510，因此其中的目标架构、容量、
Reg Vector 和部分 Tensor API 路径不能直接用于本项目。这里保留 API 选型、Layout、
内存、同步、Golden 和证据方法，并把所有平台结论交给当前 910C devkit 核验。

用户明确要求 Tensor API 时，任务卡和设计记录必须写明
`implementation_route=tensor_api_custom`。API、ABI、Layout、内存或同步无法闭合时
输出 `UNSUPPORTED` 和缺失证据，不能静默切换到 host、Triton、TileLang 或另一种
Ascend C 路线。

## 事实源和入口

1. 当前 CANN devkit 的公共 Tensor API 头文件和文档是 API/ABI 的首要事实源。
2. 官方 Tensor API 样例只能作为调用形态参考，不能替代当前头文件。
3. 本地源码仓只能参考算法、Tiling 和边界，不能推断 API 是否在 910C 可用。
4. 不直接 include `impl/` 或内部实现头文件。公共入口和命名空间以当前 SDK 为准。
5. 记录 devkit 版本、头文件路径、编译目标和最小 smoke 结果。

## API 分工

| 能力 | Tensor API 责任 | 需要另行核验的部分 |
| --- | --- | --- |
| Tensor/Pointer | `make_tensor`、`make_mem_ptr` | 地址空间、字节偏移和生命周期 |
| Shape/Layout | `make_shape`、`make_stride`、`make_layout`、`slice` | 物理布局、对齐、容量和尾块 |
| 搬运 | `make_copy`、`copy` | source/destination 位置、atom、同步和 padding |
| Cube | `make_mmad`、`mmad` | L0A/L0B/L0C、格式、K 累加、写回和同步 |
| C API 辅助 | 初始化、事件、锁、原子、缓存 | 当前 910C 的头文件、ID 和支持范围 |

Tensor API 不会自动替项目管理多核切分、异步事件、buffer 生命周期或输出 writer。
这些内容必须在 Tiling 设计和代码审查中显式闭合。

## Layout 和物理内存

- 每个输入、输出和中间 Tensor 都记录逻辑 shape、stride、dtype、Layout/Pattern、物理 shape、字节数和对齐。
- GM、UB、L1、L0A、L0B、L0C 的容量和对齐以 910C 手册及编译配置为准，不复制 950 的容量数字。
- NZ、ZN 或其它分形 Layout 需要用当前 dtype 和架构的 C0。不能把 `32 / sizeof(T)` 当作跨架构常量。
- 物理 buffer 大小按外轴、内轴、分形和 padding 计算，Host 与 Kernel 使用同一公式。
- M/N/K 尾块显式处理，padding lane 不参与 Golden 和有效输出比较。
- `make_mem_ptr` 的偏移单位以当前 API 定义为准。发现地址错位时同时检查元素偏移、字节偏移和 Layout stride。

## Copy 和 MMAD 门禁

### Copy

- 调用顺序、destination/source 顺序、atom 和 region shape 以当前头文件为准。
- 复制前记录 source/destination 的存储位置、有效元素数、物理容量、对齐和同步 owner。
- 非对齐和尾块走已核验的 padding 路径，不能让 inactive lane 进入计算。
- 不能用 Copy API 掩盖跨代布局差异。ND、NZ、ZN 和量化 scale 的物理排列必须有 `abi_crosswalk`。

### MMAD

- A、B、C 的存储位置、格式、转置、stride、K 分段和首轮累加状态必须一致。
- 结果写回由唯一 writer 负责。AIC/AIV 混合时记录生产者、消费者、flag、pipe 和尾轮 drain。
- `Mmad`、`LoadData`、`Fixpipe` 的字段单位不复用 GM↔UB DataCopy 规则。
- 高阶 MMAD 路径只有在 910C 当前 SDK 的最小编译和真机测例都通过后才能进入候选。

## 同步和生命周期

每个异步搬运或计算依赖都登记 producer、consumer、原语、ID、首轮行为、循环复用
和尾轮 drain。

- 消费者读取前等待生产者完成。
- 复用同一 buffer 前等待上一轮消费者完成。
- 首轮不等待不存在的 producer，尾轮排空所有在途事件。
- lock/unlock、SetFlag/WaitFlag、CrossCoreSetFlag/CrossCoreWaitFlag 必须配对。
- Event ID、pipe 和 mode 取值以当前 910C 文档为准，不能从 950 示例复制。
- 每个输出 tile 只有一个可证明的 writer，或明确记录原子/归约语义。

## Tiling、Golden 和验证

Host Tiling 计算对齐长度、tile 数、尾块、核间切分、UB/workspace 和必要的 Layout
参数，Kernel 只消费经过校验的字段。设计记录至少包含：

- 逻辑到物理的 `abi_crosswalk`，含 dtype、shape、stride、offset 和字节数。
- 逐级内存预算、buffer 槽位、生命周期和安全余量。
- 任务契约到实现入口、TilingKey、binary 和运行时加载的映射。
- 设备错误、越界、挂起和 timeout 的阻断策略。

Golden 必须独立于被测 Kernel，使用最终实际 H2D 物理 bytes。误差门和 bitwise 比较
不能混用，`mismatch_count` 的定义要写清楚。边界至少覆盖非对齐、尾块、多核、重复
launch、特殊值和任务契约中的全部 dtype。

## 910C 平台边界

以下内容来自上游 950/DAV_3510 路线，不能直接迁入 910C。

- `dav-3510` 编译参数和 950 专属 CMake 合同。
- RegBase、Experimental Reg Vector、`__mix__` 以及只在 DAV_3510 文档中出现的 move/mem_bar 路径。
- 950 的 UB/L1/L0 容量、C0 表、精度模型、性能数字和 event ID 结论。
- 禁用或替换本项目已有 TQue/TBuf 的规则，除非 910C devkit 明确要求。

如果需要 Tensor API 的 910C 实现，先做 API capability matrix，逐 API 记录
`supported|unsupported|unknown`、头文件证据、编译 smoke、精度 case 和运行结果。
`unknown` 不能晋升为 `supported`。

## 来源和适配说明

内容来源于 CANNBot Skills 的 `ops/ascendc-tensor-api-best-practice`，检查版本采用
仓库现有来源记录 `9adcfea34c938203c4aad91b3ce89e4c346344f6`。上游的 950/DAV_3510
工程模板、Tensor API 目标架构和 Reg Vector 结论被明确标为迁移边界，本地只采纳
可验证的 API 事实、Layout/生命周期方法和 evidence-based 验收规则。
