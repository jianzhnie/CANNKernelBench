---
name: delivery-knowledge
description: 在候选晋升后完成 wheel、归档、平台元数据和可复用知识卡沉淀。
license: Apache-2.0-derived
---

# 交付与知识

## 适用范围

合并 delivery 和 knowledge。只处理已通过晋升门禁的候选，知识卡也可以记录带完整失败证据的终止候选。

## 交付检查

运行 backend matrix，使用 `./build.sh` 构建 wheel，检查归档结构、wheel 名称和路径安全。记录 Python、torch、torch_npu、CANN、SoC、目标硬件和 commit。归档不得包含任务契约、golden、SDK、缓存、日志、旧 wheel 或路径穿越条目。交付 artifact 必须来自实际命令，不能手工伪造。

## 知识卡

记录 SoC、CANN、编译器、backend、算子族、适用 shape/dtype/layout、已验证 lever、profile、精度、回归、commit、candidate、trial 和来源。区分事实、假设和失败方案。缺少硬件、来源或验证结果的知识卡不能进入长期知识库。

## 边界

交付失败阻止发布。该 Skill 不修改候选实现、不替代 precision 或 judge，也不执行平台上传。
