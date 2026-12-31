# 项目结构与开发约定

这份指南说明 CANNKernelBench 的目录职责、公共入口和新增算子时的最小改动范围。目标是让实现、验证和提交产物各自有清晰边界。

## 目录职责

| 目录 | 只负责什么 | 不应该放什么 |
| --- | --- | --- |
| `tasks/` | 平台给出的任务契约 | 本地实现和实验日志 |
| `kernel/torch/` | PyTorch 参考行为 | NPU 专属编译逻辑 |
| `kernel/ascendc/` | Ascend C 入口和 runtime | 与其他后端共享的参考实现 |
| `kernel/triton/` | Triton-Ascend 入口和 launch 配置 | 平台提交脚本 |
| `kernel/tilelang/` | TileLang-Ascend 入口和 runtime | benchmark 结果 |
| `kernel/torch_npu/` | 仅用于已声明的 bring-up 路径 | native 后端覆盖和性能结论 |
| `tools/benchmarks/` | 对拍、性能和覆盖检查 | 算子实现 |
| `tools/packaging/` | 后端专用归档、ZIP 校验、平台提交与轮询 | 运行时实现 |
| `tools/rsi/` | campaign、评分和快照 | 平台契约源文件 |
| `docs/reports/` | 已完成实验的证据和结论 | 临时日志、CSV 和缓存 |
| `config/` | 硬件基线、Skill 组合和晋级门禁 | 运行日志和候选代码 |
| `.agents/skills/` | 本地化 Agent Skills、模板、门禁脚本和许可证声明 | 外部插件安装状态 |

## 公共入口

`kernel` 根包只暴露两类内容。

- 算子函数。名称与官方任务目录一致。
- 目录元数据。`ALL_OPERATORS`、`OPERATORS_BY_LEVEL`、`OPERATOR_SPECS` 和 `list_operators`。

算子实现采用延迟导入，因此元数据工具不需要加载 PyTorch。

```python
import kernel

all_names = kernel.ALL_OPERATORS
level3_names = kernel.list_operators("level3")
operation = kernel.get_operator("softmax")
```

新增公共算子时，保持以下三处同步。

1. 在 `tasks/level*/<operator>/` 添加完整契约。
2. 在 `kernel/_operator_catalog.py` 的对应 level 添加名称。
3. 在 `kernel/_operator_modules.py` 的 `OPERATOR_MODULES` 添加实现模块映射。

导入映射和任务目录不一致时，`python -m tools.project_status --check` 应该失败。

## 后端入口约定

目标后端保持一个算子一个公开入口文件。PyTorch 参考实现允许把同一类的简单算子放在共享模块中，根包通过统一映射暴露稳定名称。共享 runtime 逻辑放入 `_runtime.py` 或 `runtime.py`，避免在各入口复制设备检查和 launch 配置。

```text
kernel/<backend>/
├── __init__.py       # 后端元数据与公开入口
├── _runtime.py       # 可用性、能力和公共校验
├── runtime.py        # 可选的 kernel launch 实现
└── <operator>.py     # 算子适配入口
```

后端模块应提供以下元数据。

- `BACKEND_NAME`
- `SUPPORTED_OPERATORS`
- `NATIVE_OPERATORS`
- `REFERENCE_ADAPTER_OPERATORS`，如果该后端有参考适配
- `is_available(device)`

`native` 和 `reference_adapter` 的含义由 `tools/benchmarks/backend_matrix.py` 统一解释。不要把参考适配伪装成 native 覆盖。

## 日常检查

```bash
# 不依赖 PyTorch 的结构检查
make check

# 运行全部测试
make test

# 构建唯一 wheel
make build

# 查看 JSON 状态，便于 CI 或其他工具消费
python3 -m tools.project_status --json

# 检查推荐的 910C workflow 配置
make workflow-check
make contract-plan

# 生成指定后端的提交包
python3 -m tools.packaging.build_submission_archive --backend ascendc --output /tmp/ascendc.zip
python3 -m tools.packaging.build_submission_archive --backend tilelang --output /tmp/tilelang.zip
python3 -m tools.packaging.build_submission_archive --backend triton --output /tmp/triton.zip
```

正式留档时同时传入 `--package-version`，并将 `--output` 指向 `.artifacts`。版本建议包含后端名称和源码短 commit，例如 `1.0.2+triton.a3d0ff3`。

构建产物放在 `dist/`，临时 benchmark 数据放在被忽略的本地目录。提交前只保留源码、配置、文档和测试。
