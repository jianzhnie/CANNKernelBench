---
name: npu-arch
description: 识别 Ascend NPU 架构、SoC 到 DAV 架构的映射，并为编译、运行时和性能分析生成可审计的架构身份。
license: CANN-OSL-2.0-derived
---

# NPU 架构与芯片映射

## 适用范围

用于环境检查之后、任务契约冻结之前的架构身份确认。该 Skill 只确认 SoC、架构族、编译宏和动态资源来源，不代替设备探测、算子设计、编译或性能验收。

## 必须记录

- `soc`、`target_hardware` 和 `architecture` 必须来自当前硬件配置或受信任的运行时报告。
- `NpuArch::DAV_*`、`SocVersion`、`__NPU_ARCH__`、`archXX` 和编译 `arch-token` 必须成组记录。
- 910C 的 A3 路径使用 `DAV_2201`、`__NPU_ARCH__=2201`、`arch22` 和 `dav-c220` 家族映射。该映射不等同于没有运行时证据时可以伪造具体 SoC。
- `GetCurNpuArch()` 或 `GetSocVersion()` 返回 `DAV_RESV`、`RESERVED_VERSION` 或未知值时必须失败关闭，禁止默认回退到 `DAV_2201`。

## 芯片映射

| 架构族 | 代表 SoC | DAV 架构 | `__NPU_ARCH__` | 编译目录 | arch-token |
| --- | --- | --- | ---: | --- | --- |
| A2/A3 | Ascend910B、Ascend910C 家族 | `DAV_2201` | 2201 | `arch22` | `dav-c220` |
| A5 | Ascend950 | `DAV_3510` | 3510 | `arch35` | `dav-c310` |

具体字段和证据要求见 [architecture-mapping.md](references/architecture-mapping.md)。

## 动态资源

核数、UB 和其他片上资源必须通过 `PlatformAscendC` 的运行时查询接口获得，例如 `GetCoreNumAic()`、`GetCoreNumAiv()` 和 `GetCoreMemSize()`。同一架构族内的不同 SKU 不能通过硬编码典型值推断资源上限。

## 代际边界

910C 任务默认只允许 A2/A3、`DAV_2201` 和 `arch22` 经验。A5、`DAV_3510`、`arch35`、SIMT 专属路径、FP8/MXFP 专属格式和其他 950 特性必须有单独硬件证据与设计审查，不能混入 910C 候选。

## 验证

```bash
python3 .agents/skills/npu-arch/scripts/validate_architecture.py \
  --hardware-config config/hardware_910c.yaml \
  --output .artifacts/rsi/<operator>/<campaign>/gates/npu_architecture.json
```

## 边界

架构身份报告必须被环境、设计和 Profile 证据引用。架构查询失败时停止后续编译和性能结论，不修改硬件配置，也不替换候选实现。
