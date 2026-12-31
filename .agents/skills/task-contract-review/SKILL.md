---
name: task-contract-review
description: 冻结任务契约并在实现前审查接口、覆盖、入口 wiring、baseline 和 judge 准备度。
license: Apache-2.0-derived
---

# 任务契约与审查

## 适用范围

合并 task contract 和 task review。只读审查 `desc.md`、`proto.yaml`、`cases.yaml`、`golden.py` 和 task card，不修改任务、golden 或候选源码。

## 契约冻结

读取任务四件套，生成 task card，记录 operator、level、硬件、backend、golden、容差来源、验证命令和 contract hash。编辑候选前运行：

```bash
python3 .agents/skills/task-contract-review/scripts/validate_task_card.py \
  --input <task_card.yaml> --strict --output <task_card.validation.json>
```

任务卡通过结构校验后，再运行只读审查入口。

```bash
python3 .agents/skills/task-contract-review/scripts/review_task_card.py \
  --input <task_card.yaml> --strict \
  --output <task_review.json>
```

公开和 holdout case 必须保留在 card 中，隐藏数据不能复制到候选 worktree。reference adapter 和原生 Ascend 覆盖必须分开记录。

## 审查内容

检查 contract hash、硬件、level、backend、case ID 唯一性、dtype、属性、值域、shape、边界、非对齐和特殊值覆盖。确认 golden、reference、backend 和 card entry 一致，并确认 card 指向 canonical `kernel/torch`。

## 独立 judge

实现前生成只读 judge，不导入 candidate：

```bash
python3 .agents/skills/task-contract-review/scripts/validate_judge.py \
  --task-card <task_card.yaml> --calibration <judge_calibration.json> \
  --require-calibration --output <gates/judge_definition.json>
```

校准后使用 `--calibration <judge_calibration.json> --require-calibration`。签名、输出数量、shape、dtype、官方输入组、contract digest 或容差不匹配都属于硬失败。

## 边界

契约与审查只冻结行为并阻止不合格候选，不负责实现、benchmark、profile、晋升或打包。
