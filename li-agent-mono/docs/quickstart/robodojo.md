# RoboDojo 部署准备

adapter 源码保留官方任务、支持机器人、动作与评分映射。当前不能运行 CLI、synthetic eval 或 native worker：它们导入已删除的 `lia_workbench.record`／`transport`，且根 Pixi 已移除 `robodojo` 环境。

## Runtime 依赖资料

[`environment-only.patch`](../../data/benchmarks/robodojo/environment-only.patch)、[`isaac61-compat.patch`](../../data/benchmarks/robodojo/isaac61-compat.patch)、[`runtime.lock`](../../data/benchmarks/robodojo/runtime.lock)、[`isaac61.lock`](../../data/benchmarks/robodojo/isaac61.lock) 及其依赖输入文件由保留的 adapter 用于版本核对和环境重建参考。当前没有可用的 runtime 安装入口，这些文件不能单独恢复缺失的宿主记录／传输。

恢复后需核验固定资产、runtime、原生与 Inspect 动作对照、布局恢复、RGB、评分、视频和 worker 退出。`official51`、`isaac61` 是不同仿真 profile；RoboDojo 没有对应真机入口，也不宣称 SDK 5／6 数值等价。
