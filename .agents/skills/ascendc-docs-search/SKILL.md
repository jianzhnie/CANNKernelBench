---
name: ascendc-docs-search
description: 本地优先检索 Ascend C API、示例和实现资料，强制检查 API 变体与当前 CANN 版本，并生成可引用的文档路径证据。
license: CANN-OSL-2.0-derived
---

# Ascend C 文档检索

## 适用范围

用于设计、代码审查、编译失败和运行时诊断阶段的只读资料检索。默认从 `ASC_DEVKIT_DIR` 查找当前 devkit 的 API 文档、示例和实现文件，缺失时只报告在线检索建议，不自动发起网络请求。

## 查找顺序

1. `docs/zh/api/` 中按文件名和内容检索 API 文档。
2. `examples/` 中查找调用样例和性能模板。
3. `impl/` 中查找实现或 Tiling 参考。
4. 本地资源不足时，记录需要人工批准的官方在线查询，不把搜索摘要当作版本兼容结论。

API 名称必须使用 `${APIName}*.md` 进行变体搜索。无后缀、数字后缀和不同目录下的同名接口需要逐个核对 `Restriction`、`Parameters`、`Returns`、`Example` 和版本信息。

## 版本与架构

当前项目以 `config/hardware_910c.yaml` 为准，目标硬件、架构和 CANN 版本都从该文件读取。源文档中的版本、A2/A3 映射和对齐示例都必须与当前 devkit 头文件和 `npu-arch` 报告交叉验证。

## 验证

```bash
python3 .agents/skills/ascendc-docs-search/scripts/find_api_docs.py \
  --api DataCopy --json
python3 .agents/skills/ascendc-docs-search/scripts/find_api_docs.py \
  --keyword TilingKey --include-examples --json
```

兼容旧调用方时可以使用同一目录下的 Shell 包装入口。它只转发参数，不绕过
版本和离线检索边界。

```bash
.agents/skills/ascendc-docs-search/scripts/find_api_doc.sh \
  DataCopy --json
```

脚本默认离线，返回码 2 表示 devkit 目录或参数缺失，返回码 1 表示没有命中，返回码 0 表示找到资料。结果包含相对路径、资源类型、变体文件名和命中行，引用时必须保留这些字段。

## 边界

该 Skill 不安装依赖、不修改 SDK 或源码、不自动联网，也不替代目标 CANN 版本的编译、精度、性能和接口审查。在线检索必须由用户或工作流显式批准，并将 URL、版本和抓取时间写入证据。
