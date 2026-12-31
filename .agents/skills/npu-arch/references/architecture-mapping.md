# Ascend 架构身份映射

## 910C A3

本仓库的 `config/hardware_910c.yaml` 使用 `Ascend910C`、`910c` 和 `A3`。该配置选择 A2/A3 的 `DAV_2201` 家族映射，对应以下编译身份：

- `NpuArch::DAV_2201`
- `__NPU_ARCH__=2201`
- `arch22`
- `dav-c220`

`Ascend910C` 是本项目的硬件目标名，`ASCEND910B` 是部分 Ascend C API 中用于 A2/A3 家族编译选择的 `SocVersion` 名称。报告中必须同时保留原始 SoC 字段与家族映射字段，避免把家族映射误写成运行时实测结果。

## 运行时 API

`PlatformAscendC::GetCurNpuArch()` 与 `PlatformAscendC::GetSocVersion()` 是运行时身份的首选来源。返回保留值、解析失败或多个来源互相矛盾时，结果为 `unknown`，后续流程必须停止。

## 资源规则

`GetCoreNumAic()`、`GetCoreNumAiv()` 和 `GetCoreMemSize()` 的返回值应记录在环境或 Profile 证据中。架构文档里的 UB、L0C 或核数示例只能用于设计上界估算，不能替代运行时查询。

## 不允许的映射

- A3 与 `DAV_3510` 或 `arch35` 混用。
- 在 `DAV_RESV` 或 `RESERVED_VERSION` 时默认选择 2201。
- 以 `npu-smi` 主表中的 Chip Name 单独声称精确 SoC 身份。
