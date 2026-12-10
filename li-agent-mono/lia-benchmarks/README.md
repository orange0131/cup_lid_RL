# lia-benchmarks

本目录保留独立 benchmark adapter：具体 Task、原生控制映射、评分和运行装配。模型属于 `lia-policies`，独立仿真设施属于 `lia-sim`。

| 包 | 源码职责 | 当前限制 |
| --- | --- | --- |
| [RoboDojo](robodojo/README.md) | 原生任务／支持机器人、布局恢复、suite、runtime 准备、产物核对 | 导入已删除的 Workbench record／transport；包括 synthetic 路径在内均需迁移 |
| [LIBERO](libero/README.md) | Task、Inspect rollout、worker 装配与任务复核 | rollout、worker 和 review 依赖已删除的 Workbench |

两个包的 `pyproject.toml` 和测试仍在，但依赖的旧 Workbench 接口尚未迁移；当前不能通过安装新的 `./lia-workbench` 恢复它们。根 Pixi 也不再定义 `robodojo`、`workbench` 或 `isaac-vla` 环境。

## 接入原则

通用机器人实验组合 `lia-robots` 与 `lia-sim`。官方 benchmark 已定义本体、世界和任务时，适配器包装其原生整体，保留机器人、低层控制、任务条件与评分语义。训练、checkpoint 和模型服务属于外部系统。

接入须保留一次原生动作或固定物理控制区间的语义，区分初始化动作与模型动作。计划动作、实际执行、停止确认和任务结果分别记录；通用记录 SDK 不替代原生评分或任务记录 schema。

恢复依赖后须重跑运行、记录和评分验收，不能沿用旧通过结论。
