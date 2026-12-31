# 当前项目兼容性边界

项目配置由 `config/hardware_910c.yaml` 统一提供，当前目标为 Ascend910C、A3、Python 3.13 和 `bisheng`。本地文档搜索只提供候选资料，不能把源 Skill 中的 CANN 8.5、9.0 或其他 A3/DAV 描述直接当作当前环境结论。

检索到 API 后必须复核以下内容：

- 目标头文件和库来自当前 `ASCEND_HOME_PATH`。
- SoC、`DAV_*`、`archXX` 和编译宏与 `npu-arch` 报告一致。
- 对齐、stride、repeat、workspace、dtype 和返回值限制来自当前版本文档。
- 代码示例中的同步和资源生命周期能映射到当前任务契约。
