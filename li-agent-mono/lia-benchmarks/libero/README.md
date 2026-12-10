# LIBERO adapter

`lia-benchmark-libero` 保留 LIBERO Panda 的 Task、Inspect rollout、worker 和复核代码。当前不能运行：`rollout.py`、`worker.py`、`review.py` 和 `failures.py` 导入已删除的 `lia_workbench.record`、`transport` 或运行时。

| 模块 | 职责 |
| --- | --- |
| `task.py` | 释放、接触和稳定判定 |
| `rollout.py` | `LiberoEmbodiment`、Inspect／OpenPI／worker 的组合及运行证据 |
| `worker.py` | 在独立进程承载 `lia_sim.libero_isaac` |
| `review.py` | 从记录重算任务结果并导出视频 |
| `failures.py` | 取消与故障验收 |

物理场景和 OSC 留在 `lia-sim`，模型接入留在 `lia-policies/lia_policies/openpi`。一次动作对应固定物理控制区间，执行完成与目标到达、Task 成功分别判定。初始化动作与模型动作分别记录。

元数据中的 `lia-openpi-rollout`／`lia-openpi-review` 入口仍指向这些模块，不代表可用。旧 Pixi 环境和 Workbench Journal 已移除；迁移需重新确定进程传输、记录与运行生命周期。
