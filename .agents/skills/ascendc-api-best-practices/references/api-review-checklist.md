# 910C API 审查清单

- API 文件名和数字后缀变体已全部检索。
- `Restriction`、参数类型、单位、返回值和示例来自当前 devkit。
- GM/UB 搬运已核对 32B 对齐、stride、gap、blockLen、尾块和写回范围。
- TBuf/TQue 生命周期、事件同步、原子开关和资源峰值已记录。
- repeat 上限、Reduce 临时空间、Cast RoundMode 和累加 dtype 已记录。
- Host/Device 头文件边界、设备查询顺序和错误返回已核对。
- A5/DAV_3510 专属 API、旧架构性能数字和未经验证的兼容性结论已排除。
- compile smoke、precision case、hardware、CANN、arch token 和 source digest 已写入计划。
