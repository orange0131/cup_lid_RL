# Lemon-cut 实验实施计划

> 状态：首次 lemon-cut 实验的历史实施记录。下文 MCAP 是当时的记录格式；当前实验使用原生 RRD，现行配置与运行方法见该任务配套 spec 和 quickstart。

**Goal:** 通过 Workbench 执行 franka_lsharpa_rg20 的 lemon-cut 任务并保留完整退出证据。

**Architecture:** 一个实验模块装配现有 episode、Policy、本体和 ROS 适配；设备转换属于 lia-robots，任务阶段属于 Policy。

**Tech Stack:** Python、Inspect、ROS 2 Humble、MCAP、Pixi、pytest。

**Spec:** [行为与验收](spec.md)。

## 全局约束与审查重点

- 只使用根 Pixi 环境；不启动设备、不改任务值或 CSV、不自动提交。
- 检查 G20 保留槽、单次取消、部分准备失败、stop 失败时恢复、增益写入失败／超时后的恢复。
- 感知时钟不冒充新观测；清理错误不可被取消吞掉。
- 基础 Workbench 环境仍可导入并运行无机器人实验。

## 任务 1：设备适配

- [x] 在 `lia-robots/tests/test_lemon_cut_adapters.py` 验证 Sharpa/G20 预设映射、限位、Isaac/JTC 参数名、验证只读、原子写入／读回、恢复和失败。
- [x] `robots/franka_lsharpa_rg20.py` 增加 `HandPresets.resolve(hand, names, positions)`，复用 codec；`robots/gains.py` 增加 `ControllerGains(ros, node, *, layout, timeout_s, on_event)` 的 validate/apply/restore。
- [x] 本体观测补充 clock_id，并使用已有双臂假设备测试核对。

## 任务 2：Policy 接线

- [x] complete 动作声明 request_stop 与 stop_reason；用现有 Policy 测试核对。
- [x] 感知改为注入 clock，node 接受 use_sim_time；测试捕获时钟、过期、取消与资源关闭。
- [x] 运行受影响的 lemon-cut 测试，维持无 lia-robots 导入。

## 任务 3：实验

- [x] 新增 `lia_workbench/experiments/lemon_cut.py`，配置本体、规划、手部、增益、感知、可选场景 reset，复用 episode 执行。
- [x] 新增 `lia-workbench/tests/test_lemon_cut_experiment.py`，使用测试内假设备／服务，覆盖两个后端、无动作 Setup、完成、上限、取消、初始化失败和清理顺序。
- [x] 加入 Pixi 定向验证入口，更新包入口和实验 quickstart；核对示例及链接。
- [x] 完成一次独立审查及必要修复，记录验证范围。
