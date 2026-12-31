# 运行时错误诊断流程

## 证据优先级

1. `aclGetRecentErrMsg()` 的原始文本和返回码。
2. 与该调用对应的 plog 行、时间戳和 run ID。
3. 环境报告中的 SoC、CANN、`ASCEND_OPP_PATH`、库路径和设备状态。
4. 候选的 source digest、binary digest、TilingKey 和安装包清单。

## 分类别检查

- 参数类先在 CPU 或 Host 层复现，核对任务 `proto.yaml`、dtype、shape、属性和空指针。
- `561002` 先检查每个 Tiling 分支是否设置 TilingKey，确认没有除零、越界和不支持的尺寸。
- `561003` 或 `561112` 依次核对 TilingKey/SEL、SoC、vendor、安装路径和 OPP 动态库，不直接修改环境后重跑。
- `507035` 先检查 UB 端 32B 对齐、DataCopyPad 的 GM 到 UB 参数、UB 预算和边界搬运，再收集设备 dump。
- `361xxx` 记录同步点和设备状态，不能把 Runtime 报错直接归因于 kernel 代码。
- `EE1016` 或 `107030` 检查 capture 是否允许同步内存操作，并判断是执行方违反约束还是检测层报告。

## 未知码

未知码保留原始文本、行号和上下文，调用官方错误码文档或 `aclGetRecentErrMsg()` 继续确认。报告状态为 `diagnostic_required`，不得自动标记为通过。
