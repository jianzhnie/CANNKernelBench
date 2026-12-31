# 任务契约

`tasks/<level>/<operator>/` 是 campaign 的不可变输入。设计或编辑实现前必须先读取这些文件。

| 文件 | 契约职责 |
| --- | --- |
| `desc.md` | 算子语义和约束 |
| `proto.yaml` | 函数签名、输入、输出、属性和 dtype |
| `cases.yaml` | 公开测例、值域、shape 和测例元数据 |
| `golden.py` | 契约校验使用的独立参考实现 |

实现前创建任务卡，至少包含以下字段。

- `operator`、`level` 和 `target_hardware`
- 契约文件路径和内容哈希
- 选定后端和备用路由
- 精度和性能命令
- holdout 策略和 artifact 目录

任务卡可以描述实验，但不能替代官方契约。隐藏或 holdout 测例必须留在候选源码树之外。
