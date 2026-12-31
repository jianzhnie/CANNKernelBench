# 910C 代码审查规则索引

| 规则组 | 检查内容 |
| --- | --- |
| RED | 除零、越界、溢出、未初始化、空指针、数据竞争、资源泄漏和 64 位 GM 偏移 |
| HOST | InferDataType、REG_OP、platform 参数、Tiling 取值和空 tensor 闭环 |
| KERNEL | DataCopyPad、对齐、Alloc/Free、repeat 上限、TilingKey、队列和同步配对 |
| LOG | 日志级别、错误码注册、首报根因和失败返回 |
| PREC | 累加 dtype、舍入、特殊值、尾块和输入输出布局 |
| SUNSET | 已废弃 API、旧宏和不再适用的架构路径 |
| API | Host/Device 头文件边界、标准库数学函数、动态内存和 GlobalTensor 标量访问 |

本地静态脚本当前覆盖一组高价值规则，其他规则仍需按本索引进行人工审查。规则命中不等于运行时已复现。
