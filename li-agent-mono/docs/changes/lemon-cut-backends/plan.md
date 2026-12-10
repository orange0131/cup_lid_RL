# Lemon-cut 双规划后端实施计划

> 使用 superpowers:executing-plans 在当前会话逐项实施。

**Goal:** 两个可分别运行的 Policy，共享任务流程而保留后端能力差异。

**Architecture:** `policy.py` 负责阶段与执行；`planning.py` 负责目标和关节约束；`moveit.py`、`pyroki.py` 负责规划请求。PyRoki 计算扩展在 lia-robots 内，任务不复制插值实现。

**Tech Stack:** Python、NumPy、PyRoki、Inspect、Pixi、pytest。

**Spec:** [设计与验收](spec.md)。

## 约束与审查重点

- 保留既有 MoveIt 行为、任务数值、标定、CSV 和逐点执行。
- Policy 测试不导入 lia-robots，不新增依赖；不连接设备。
- 检查 seed 不替换实测起点、公共名与 URDF 名映射、双臂重叠、变换方向、非活动关节保持。
- 本次改动继续留在当前工作区，不自动提交已有修改。

## 任务 1：PyRoki 点到点规划

- [x] 在 `lia-robots/tests/test_planning.py` 添加具名多链目标、seed、任务区间、缩放与无效输入用例，运行并确认失败。
- [x] 扩展 `Pyroki.plan(chain, start, goal, *, limits, seed=None, joint_bounds=None, velocity_scale=1., acceleration_scale=1.)`，`chain` 可为单个名字或名字元组；增加 `joint_limits` 属性。多链输出一条同步轨迹。
- [x] 运行 `pixi run --locked python -m pytest lia-robots/tests/test_planning.py lia-robots/tests/test_start_bounds.py -q`。

## 任务 2：两个 Policy 入口

- [x] 为两个入口添加共享流程测试；PyRoki fake 严格接受实际支持的参数。检查全阶段、单臂保持、双臂目标、基座帧与 CSV。
- [x] 从 `planning.py` 提取 `motion_target`；MoveIt 专用 `motion_request` 移入 `moveit.py`。共享 Policy 通过 `_trajectory_for(stage, targets)` 取得轨迹。
- [x] 实现 `PyrokiLemonCutPolicy(..., limits=...)`：复制配置中的输出帧为模型链基座，按链名字和 URDF 顺序生成请求；不传 MoveIt 参数。保留原包入口别名。
- [x] 运行 `pixi run --locked -e policies lemon-cut-check`。

## 任务 3：文档与复核

- [x] 更新包接口、支持范围和受影响的架构／quickstart 说明；核对示例语法和链接，执行 `git diff --check`。
- [x] 一次独立审查；按发现追加必要用例并修复，记录检查结果，不重复无关测试。
