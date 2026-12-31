# Ascend C 运行时错误码映射

| 代码 | 分类 | 说明 | 建议证据 |
| --- | --- | --- | --- |
| `161001` | parameter | 参数为空指针 | 调用参数、输入输出 tensor 和契约 |
| `161002` | parameter | 参数或 dtype/shape 组合非法 | schema、dtype、shape 和属性 |
| `361001` | runtime | Runtime API 调用异常 | `aclGetRecentErrMsg()`、设备状态、同步点 |
| `507035` | vector_core_exception | 向量核异常 | UB 对齐、DataCopyPad、UB 容量和 kernel dump |
| `561002` | tiling | Tiling 处理异常 | TilingKey、分支、边界和 shape 上限 |
| `561003` | kernel_lookup | 找不到匹配的 kernel | SEL、TilingKey、SoC、vendor 和安装路径 |
| `561107` | environment | 缺少 `ASCEND_OPP_PATH` | 环境快照和 OPP 路径 |
| `561112` | kernel_package | 算子二进制包未加载 | 安装包、动态库路径和版本 |
| `EE1016` | external_constraint | capture 模式拒绝同步操作 | capture 状态、同步调用和归属方 |
| `107030` | external_constraint | 外部执行约束冲突 | capture 状态和运行时日志 |
| `E89999` | tiling | Vector Tiling 校验失败 | Tiling 参数与规格对账 |
| `E69999` | device_internal | Cube 内部错误 | kernel dump、设备状态和二进制 |
| `EZ9999` | parameter | OPS 空指针错误 | 属性指针和调用参数 |

`161xxx`、`361xxx`、`561xxx` 中未列出的代码只按家族分类，原因字段必须是 `unknown_code_in_family`。不能根据数字的尾数推断具体组件。
