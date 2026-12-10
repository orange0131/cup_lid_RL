# RoboDojo adapter

`lia-benchmark-robodojo` 保留 `lia_robodojo` 包、CLI 及 Inspect 插件声明，用于包装官方完整环境、Task 和 scorer。当前 runner、Embodiment、协议和产物工具依赖已删除的 Workbench record／transport 模块，CLI 和 synthetic eval 也不能按旧流程运行。

| 模块 | 职责 |
| --- | --- |
| `benchmark.py`、`suite.py` | 官方配置、布局和 suite 计划 |
| `runtime.py`、`assets.py` | 固定源码、运行环境和资产校验 |
| `embodiment.py`、`client.py`、`worker.py`、`native.py` | Inspect 与完整原生环境之间的动作／观测映射 |
| `runner.py`、`artifacts.py`、`results.py` | 调度、记录和结果核对 |
| `policies.py`、`replay.py`、`diagnostics/` | Hold／Trace 验证、原生对照及诊断 |

固定 patch、依赖 lock 和配置位于 [`data/benchmarks/robodojo/`](../../data/benchmarks/robodojo/)。`official51` 与 `isaac61` 是 adapter 的 runtime profile 名称，不等于当前 Pixi 已提供可运行的 benchmark 环境。

Task／动作／评分语义见[接入契约](docs/integration.md)。恢复传输和记录后需重新检查 worker 退出、布局恢复、来源图像和评分，不以 inventory 或保留测试代替运行验收。
