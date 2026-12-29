# Agent 后端和精度基线

本文的 CPU/NPU 运行结果是历史快照，记录的测试数量和设备标签不代表当前环境
状态。重新验证时请使用 [`docker_env.md`](../../docker_env.md)、`config/hardware_910c.yaml` 和本页的命令，
并保存完整命令输出。

## 运行环境

本节使用历史环境清单中指定的 `hyper-parallel-cann9.1-env` 容器。当前 CANN 9.2.1 结果请看 [`cann92_ascendc_validation.md`](cann92_ascendc_validation.md)。

| 项目 | 结果 |
| --- | --- |
| Python | 3.12.13 |
| torch | 2.14.0+cpu |
| torch_npu | 2.14.0 |
| Triton | 3.2.0 |
| CANN | 9.1.0 |
| npu-smi 设备标签 | `Ascend910` |
| 配置目标 | `Ascend910C / A3` |

容器设备的 `npu-smi` 标签为 `Ascend910`，与当前 910C 配置没有完成型号一致性确认。因此本报告中的 NPU 结果只能作为开发 Smoke 证据，不能作为 910C 晋级证据。

## 后端覆盖盘点

本节的覆盖数字按当前工作树源码元数据核对。`HEAD` 为 `9be358d`，工作树中
还有未提交的 Ascend C 改动。后面的 CPU/NPU 数字仍是此前容器运行的历史快照，
不能与当前覆盖数字拼接成一次新的完整验证。

当前 60 个算子、3 个目标后端的状态如下。

| 后端 | 原生实现（本次核对快照） | composite / reference adapter | 缺失入口 |
| --- | ---: | ---: | ---: |
| Ascend C | 26 | 34 composite | 0 |
| TileLang | 5 | 55 reference adapter | 0 |
| Triton-Ascend | 23 | 37 composite | 0 |

Triton-Ascend 当前 60 个算子均有独立模块和公开入口。23 个入口使用 Triton kernel，37 个入口使用独立 composite route 执行官方契约实现。Ascend C 当前 60 个算子均有独立模块和公开入口，其中 26 个入口使用 Ascend C kernel，34 个入口使用 composite route。`conv_2d`、`depthwise_conv_2d`、`q4_0_dequant_matmul`、`grid_sampler_3d`、`attention_residual` 和 `dynamic_mx_quant` 的少数边界路径使用 host correctness fallback，以保持冻结 CPU golden 的累加和舍入语义。composite route 保留后续 kernel 下沉点，不能等同于独立 C++ 或 Triton kernel。

## CPU 契约对拍

使用 `validate_all_cpu.py`，固定 seed 为 `20261227`。

| Level | 通过 | 失败 | 跳过 | 运行限制 |
| --- | ---: | ---: | ---: | --- |
| Level 1 | 27 | 0 | 13 | 5M elements |
| Level 2 | 166 | 0 | 94 | 5M elements |
| Level 3 | 135 | 0 | 405 | 200K elements，5M 版本超时 |
| Level 4 | 89 | 0 | 171 | 5M elements |
| Level 5 | 63 | 0 | 37 | 5M elements |

已执行用例没有发现精度失败。跳过用例仍需在后续按算子拆分，不能视为通过。

## NPU Smoke

在 `npu:0` 上使用固定小尺寸完成多后端对拍。

| 算子 | 路径 | 结果 |
| --- | --- | --- |
| `exp` | raw PyTorch、torch_npu、Ascend C、Triton-Ascend | 通过，最大误差 0 |
| `swi_glu` | raw PyTorch、Ascend C、Triton-Ascend | 通过，最大误差 0 |
| `rms_norm` | raw PyTorch、torch_npu、Ascend C、Triton-Ascend | 通过，最大误差 0 |
| `softmax` | raw PyTorch、Ascend C、Triton-Ascend | 通过，最大误差 0 |
| `dynamic_quant` | raw PyTorch、Ascend C、Triton-Ascend | 通过，Triton 最大绝对误差 `1.86e-9` |
| `TileLang` | 所有 Smoke | 容器未安装，未执行 |

Level 1–2 官方 NPU precision gate 在 `max-elements=200000` 下通过，结果为 `pass=8, fail=0, skip=292`。新增 Ascend C softmax 直接覆盖了 FP32 行宽 1、7、17、128、2048 以及 FP16、BF16 行宽 17，最大误差分别为 `1.49e-8`、`6.10e-5` 和 `0`。RoPE native 路径覆盖两个 layout、两种 rotary mode 和三种浮点 dtype，FP32 最大误差为 `4.77e-7`。cummin native 路径覆盖重复最小值的索引规则和四种 dtype，值与索引均与 `torch.cummin` 一致。`grid_sampler_3d` 的 nearest 分支已按 float16 坐标和 round-to-even 规则对齐 golden。

原生入口冒烟使用每个后端的首个官方 case，并将 5M 元素作为单例上限。Ascend C 结果为 `13 pass, 0 fail, 2 skip`，`apply_rotary_pos_emb` 和 `transpose` 首个官方 case 超过单例上限，RoPE 已用小尺寸、两个 layout 和两种 mode 直接完成 NPU 对拍。Triton-Ascend 结果为 `20 pass, 0 fail, 3 skip`，跳过项是首 case 超过上限的 `apply_rotary_pos_emb`、`linear_cross_entropy` 和 `transpose`。动态量化宽行路径允许 int8 输出按任务契约出现 ±1 的舍入差异，scale 仍按浮点阈值对拍。

## 已修复问题

- Triton-Ascend 多个入口未导入运行时内核符号，执行时会触发 `NameError`。
- Ascend C SwiGLU 入口未导入 `_canonical_input`。
- Triton dynamic quant 返回了多余的 scale singleton 维度，导致对拍广播后误报较大相对误差。
- Triton dynamic quant 的宽行归约在 CANN 9.x 上出现少量单计数舍入差异，已增加受边界约束的代数 fallback，并将 int8 比较阈值统一到任务契约。
- NPU `grid_sampler_3d` nearest 分支的 float16 坐标舍入与 CPU golden 不一致。

项目测试套件在该容器内为 `36 passed`。TileLang-Ascend 当前未安装，TileLang 原生冒烟和 NPU 对拍仍待具备对应运行时的环境执行。

历史运行中的 `make workflow-check` 通过了配置校验，但显示实际 `npu-smi` 标签为
`Ascend910`。这不满足 `config/hardware_910c.yaml` 的 `Ascend910C` 型号匹配，
因此不能当作 910C 环境门禁通过。仓库源码 wheel 可以生成 `kernel-*.whl`，
平台提交归档则必须生成 `cann_bench-*.whl`。

## 下一批开发顺序

1. 按 Level 2 的归约、索引和量化算子扩展 Ascend C 原生实现。
2. 对已有 Triton 原生入口逐算子运行官方 cases，清除执行时符号和边界错误。
3. 安装并验证 TileLang-Ascend 后，先实现与 Triton 共享布局策略的 Level 1–2 算子。
4. 每个原生实现必须通过 CPU contract、NPU precision、profile schema 和 package gate，才能从 adapter 状态晋级。

当前已经可以用 `make task-cards` 生成并严格校验全部 60 张 task card。Triton 的 60 个入口在 `max-elements=200000` 的官方 NPU 对拍中得到 `207 pass, 0 fail, 993 skip`。skip 用例需要在更高元素上限下继续执行，composite route 仍需逐算子下沉为专用 Triton kernel。
