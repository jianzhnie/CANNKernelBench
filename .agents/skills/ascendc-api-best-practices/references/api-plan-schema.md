# API 计划字段

每个 API 条目至少包含以下字段：

```yaml
name: DataCopyPad
side: kernel
doc_reference: docs/zh/api/DataCopyPad.md
signature_verified: true
restriction_verified: true
architecture_verified: true
compile_smoke: command-or-artifact
precision_case: case-id
evidence: [doc-reference, header-reference]
```

`doc_reference` 必须指向当前 devkit 或已记录版本的文档。`architecture_verified` 不能只依据 Chip Name，必须与 `npu-arch` 结果一致。
