---
name: ascendc-api-best-practices
description: 为 Ascend C 910C 候选核对 API 签名、参数单位、对齐、生命周期、精度和架构限制，并在实现前生成可审计的 API 计划。
license: CANN-OSL-2.0-derived
---

# Ascend C API 最佳实践

## 适用范围

用于任务契约审查之后、Tiling 设计和候选实现之前。覆盖 DataCopy/DataCopyPad、TBuf/TQue、Vector/Cube、Reduce、Cast、跨核同步、Host Runtime、原子和 HCCL/Hcomm 接口。它提供 API 选型和接口门禁，不替代当前 CANN 头文件、最小编译、精度或性能验证。

## 使用顺序

1. 读取任务契约、`config/hardware_910c.yaml` 和 `npu-arch` 报告。
2. 通过 `ascendc-docs-search` 查找当前 devkit 的 API 文档、所有文件名变体和示例。
3. 逐项核对 `Restriction`、`Parameters`、`Returns`、`Example`、头文件签名、参数单位和 dtype。
4. 在 API 计划中记录架构、版本、文档路径、编译 smoke、精度测例和证据。
5. 通过 API 计划门禁后再进入 Tiling 设计和候选实现。

## 910C 强制规则

- 目标配置由 `config/hardware_910c.yaml` 提供，架构身份必须来自环境和 `npu-arch` 证据。
- 严格 32B 连续对齐才使用 `DataCopy`，非对齐或未知对齐优先使用 `DataCopyPad`。尾块必须区分有效长度和对齐长度。
- `TQue`、`TBuf`、`EnQue/DeQue`、`SetFlag/WaitFlag` 和 `CrossCoreSetFlag/CrossCoreWaitFlag` 必须成对，UB 和 workspace 预算要覆盖峰值生命周期。
- `repeatTime` 若为 `uint8_t`，每批最多 255。归约、Cast、广播和长链累加必须记录中间 dtype、舍入和临时空间。
- 生产路径禁止逐元素 `GlobalTensor::GetValue/SetValue`、标准库数学函数和动态内存。低频 `LocalTensor::GetValue(0)` 需要说明用途。
- NDDMA、`LoadData2DParamsV2`、`LoadData2DMxParams`、RegBase/DIST_BRC、`FixpipeParamsArch3510`、`DAV_3510` 和 `arch35` 特性默认禁止进入 910C 候选。

详细规则见 [api-rules.md](references/api-rules.md)，审查清单见 [api-review-checklist.md](references/api-review-checklist.md)。

## 验证

```bash
python3 .agents/skills/ascendc-api-best-practices/scripts/validate_api_plan.py \
  --input .artifacts/rsi/<operator>/<campaign>/design/api_plan.yaml \
  --hardware-config config/hardware_910c.yaml \
  --output .artifacts/rsi/<operator>/<campaign>/gates/ascendc_api_best_practices.json
```

## 边界

该 Skill 只审查 API 计划和文档证据，不修改 SDK、任务契约或候选源码。API 计划通过不代表编译、运行、精度和性能已通过，所有结论仍需绑定目标 CANN、SoC、commit 和验证命令。
