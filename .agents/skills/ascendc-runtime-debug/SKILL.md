---
name: ascendc-runtime-debug
description: 解析 Ascend C 运行时错误码和 plog 日志，按参数、Runtime、Tiling、Kernel 加载和设备异常分类并生成下一步证据清单。
license: CANN-OSL-2.0-derived
---

# Ascend C 运行时错误解析

## 适用范围

用于候选运行或精度门禁失败后的只读诊断。输入可以是 aclnn 返回信息、`aclGetRecentErrMsg()` 内容或 `plog` 日志。输出是错误码分类、原始行号、证据缺口和建议的下一步检查。

## 快速分流

| 错误码 | 分类 | 首要证据 |
| --- | --- | --- |
| `161001`、`161002` 或其他 `161xxx` | 参数校验 | dtype、shape、属性、空指针和契约边界 |
| `361001` 或其他 `361xxx` | Runtime | `aclGetRecentErrMsg()`、设备状态、环境快照和同步点 |
| `507035` | 向量核异常 | UB 32B 对齐、DataCopyPad 参数、UB 边界、kernel dump |
| `561002` | Tiling 失败 | TilingKey、分支覆盖、除零、数组边界和 shape 上限 |
| `561003`、`561112` | Kernel 查找或加载 | SEL/TilingKey、SoC、vendor、安装包和 `ASCEND_OPP_PATH` |
| `561107` | 环境变量 | `ASCEND_OPP_PATH`、`LD_LIBRARY_PATH` 和环境报告 |
| `EE1016`、`107030` | 外部约束冲突 | capture 模式、同步内存操作及执行方归属 |

完整映射见 [error-codes.md](references/error-codes.md)。未知错误码仍然必须保留原始行并标记为 `unknown`，不能自动猜测根因。

## 调试顺序

1. 在返回错误的同一调用点获取 `aclGetRecentErrMsg()`，并保存返回码和调用参数摘要。
2. 使用 `parse_plog.py` 解析 plog，保留原始文件路径、行号、时间和关联的 run ID。
3. 先区分参数、Runtime、Tiling、Kernel 加载和设备异常，再查环境、二进制和 kernel 内部证据。
4. 把证据写入 `.artifacts/rsi/<operator>/<campaign>/runtime_debug/`，不要在诊断步骤修改候选源码。
5. 未知码、保留架构值、缺少 plog 或证据互相矛盾时进入人工复核，不得用重跑掩盖失败。

## 验证

```bash
python3 .agents/skills/ascendc-runtime-debug/scripts/parse_plog.py \
  --input /path/to/plog-pid_123.log \
  --output .artifacts/rsi/<operator>/<campaign>/runtime_debug/error_report.json
```

已有错误码文本或运行时输出可以直接使用轻量解析器。

```bash
python3 .agents/skills/ascendc-runtime-debug/scripts/parse_runtime_error.py \
  --input /path/to/runtime_error.txt \
  --output .artifacts/rsi/<operator>/<campaign>/runtime_debug/runtime_error.json
```

## 边界

该 Skill 只解析日志和生成诊断证据，不修改任务契约、候选实现、环境变量或安装包，也不把错误码分类当作精度或性能通过条件。运行时错误必须路由到独立的修复或复核步骤。
