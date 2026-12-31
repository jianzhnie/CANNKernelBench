# CANNKernelBench 环境记录

## 默认开发环境

开发命令统一从仓库根目录入口开始。该脚本是本项目的默认环境来源，配置文件中的
`environment.setup_script` 也指向它。

```bash
source /home/jianzhnie/llmtuner/llm/CANNKernelBench/set_env.sh
```

环境对齐检查：

```bash
python3 .agents/skills/environment-ascend-910c/scripts/check_910c_env.py \
  --config config/hardware_910c.yaml --json
```

下方容器表格是目标 NPU 容器的探测记录，用于构建和真机验证。它不改变本地开发入口。

## 容器实际运行环境

本文档只记录 `hyper-parallel-cann9.2-env` 容器的实际探测结果。版本字段来自容器内命令或 Python 包元数据。
该容器记录使用 CANN 9.2.1，是历史验证快照，不替代当前根目录 `set_env.sh` 加载的 CANN 9.2.5 开发环境。

## 容器与镜像

| 项目 | 实际值 |
| --- | --- |
| 容器名 | `hyper-parallel-cann9.2-env` |
| 容器 ID | `9e8b8fde0d9159961e2bedc3af36b30eebf0aceb4171bc35ad5365d06d357fdf` |
| 镜像 | `hyper-parallel-npu:cann9.2.1-torch214` |
| 镜像摘要 | `sha256:0d3187a69bb909868ddb3934a032338c9d7082fbe08ca3a7f96a66edc8f0d9a8` |
| 共享目录 | `/home/jianzhnie/llmtuner` 挂载到容器同路径 |
| CANN 根目录 | `/usr/local/Ascend/cann-9.2.1` |
| `ASCEND_HOME_PATH` | `/usr/local/Ascend/cann-9.2.1` |
| 架构 | AArch64 |

## Python 与依赖

| 组件 | 实际版本 |
| --- | --- |
| Python | 3.12.16 |
| torch | 2.14.0+cpu |
| torch_npu | 2.14.0 |
| `triton-ascend` 发行包 | 3.2.1 |
| `triton` 发行包 | 3.5.0 |
| `import triton; triton.__version__` | 3.2.0 |
| HyperParallel | 1.2.0.dev0 |
| HyperMulticore | 0.1.0.dev0+pt.2.14.0 |
| Transformers | 5.19.0 |
| OmegaConf | 2.3.0 |
| ANTLR Python runtime | 4.9.3 |
| pytest | 8.3.2 |
| Ruff | 0.17.3 |

## 设备与工具

| 项目 | 实际结果 |
| --- | --- |
| NPU 数量 | 4 个 `Ascend910` 设备，每个设备 2 个芯片 |
| `npu-smi` 健康状态 | 设备探测时为 `OK` |
| `torch.npu.is_available()` | `True` |
| `bisheng` | 可用 |
| `msprof` | 可用 |
| `npu-smi` | 可用，版本 `26.0.rc3` |
| `npu-compute` | 未提供 |
| `npu-objdump` | 未提供 |
| 项目工作流配置检查 | `WORKFLOW-CONFIG-OK` |

## 可复现探测命令

```bash
docker exec hyper-parallel-cann9.2-env bash -lc \
  'cd /home/jianzhnie/llmtuner/llm/CANNKernelBench && \
   python -m tools.workflow_config --check && \
   python -c "import importlib.metadata as metadata; import torch, torch_npu, triton; print(torch.__version__); print(torch_npu.__version__); print(\"triton-ascend\", metadata.version(\"triton-ascend\")); print(\"triton-dist\", metadata.version(\"triton\")); print(\"triton-runtime\", triton.__version__); print(torch.npu.is_available())" && \
   command -v bisheng && command -v msprof && npu-smi info'
```
