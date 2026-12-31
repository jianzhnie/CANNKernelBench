# 文档检索策略

## 资源根目录

优先使用命令行参数 `--devkit-root`，否则读取 `ASC_DEVKIT_DIR`。资源根目录应包含 `docs/zh/api`，并可选包含 `examples` 和 `impl`。

## 变体和证据

- API 搜索匹配完整文件名 `APIName*.md`，保留所有变体，不凭基础文件名猜测接口语义。
- 内容搜索记录相对路径、行号和上下文摘要。
- 结论引用前先核对 `Restriction`、参数单位、返回值和示例，随后对照 CANN、SoC 和 arch token。
- 文件不存在时报告 `missing_local_docs`，不伪造在线结果。

## 网络边界

本地脚本不发起网络访问。在线文档只能作为人工批准的兜底来源，证据需要包含 URL、版本、发布日期或抓取时间，以及与本地 devkit 的差异说明。
