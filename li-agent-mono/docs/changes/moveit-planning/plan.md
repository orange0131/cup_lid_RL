# MoveIt 规划实施计划

**目标：** 扩展现有 MoveIt 封装并接通 lemon-cut，删除任务专用 Motion 包装要求。

**架构：** 任务生成直接可传给 `plan()` 的参数；MoveIt 封装 SRDF 组解析、ROS 消息和结果检查；通用轨迹保留原生时间与导数。

**技术：** Python、NumPy、SciPy、ROS 2 Humble MoveIt。规格见 [spec.md](spec.md)。

## 全局约束

不修改任务配置、标定和 CSV；Policy 测试不导入机器人包。环境仅通过根 Pixi 管理。规划不执行设备动作。限定相关测试，不运行全仓库套件。实现留在当前工作区，提交另按用户指示。

## 复核重点

组合组与串联链混淆；seed 覆盖实测起点；插值内部越界而端点合法；返回非活动关节发生运动；ROS 帧和设备关节映射被默默猜测。各项分别纳入下面的测试。

## 1. 保留带导数的轨迹

文件：`lia-robots/src/lia_robots/core/motion.py`、`lia-robots/tests/test_motion.py`。

- [x] 添加时间不均匀、非零中间导数、三次／五次插值和内部极值的失败测试。
- [x] `Trajectory` 增加可选导数，保留 `sample(t)`；`from_path()` 显式生成原有零导数。提供 `bounds(order=0)` 检查多项式区间极值。
- [x] 运行 `pixi run --locked python -m pytest lia-robots/tests/test_motion.py -q`，预期全部通过。

## 2. 原生 MoveIt 请求与结果

文件：`planning/moveit.py`、`tests/test_moveit_backend.py`、必要的 `tests/test_start_bounds.py`。

- [x] 添加真实 ROS 消息组成的假服务测试，覆盖 spec 列出的请求与失败情形。
- [x] 按 spec 的 `plan()` 签名实现组解析、目标与约束；保留独立 FK／IK。位置区间通过 `joint_limits` 暴露。
- [x] 读取服务端时间及导数，构造任务 1 的 `Trajectory`；验证名称、起点、目标、非活动关节和区间极值。去掉空场景门禁与路径重新定时。
- [x] 运行 `pixi run --locked python -m pytest lia-robots/tests/test_moveit_backend.py lia-robots/tests/test_start_bounds.py -q`，预期全部通过。

## 3. 直接接入 Policy

文件：`lia-policies/lia_policies/lemon_cut/{planning,policy}.py`、对应测试。

- [x] 本地假规划器改为 `model.state/joint_limits/plan`，结果提供 `joints/duration/sample`；测试不导入 `lia-robots`。
- [x] `motion_request()` 输出直接用于 `motion.plan(**request)` 的参数；任务选择实际 `planning_group`、目标、seed 和边界。
- [x] Policy 删除 `motion.validate()`，根据实测状态生成请求；规划轨迹按控制时刻求值，录制回放保持原实现。
- [x] 验证直连请求、非零中间运动、完整阶段、原始 CSV 样本及取消、失败、漂移。
- [x] 运行 `pixi run --locked -e policies lemon-cut-check`，预期全部通过。

## 4. 原生验收与文档

文件：`lia-robots/tests/test_moveit_native.py`、相关 README／架构／quickstart／测试说明。

- [x] 隔离无控制器的模型和服务中启用 OMPL 时间参数化及 Pilz，检查单臂 LIN、双臂联合关节规划、原生时间与导数。
- [x] 运行 `pixi run --locked robots-moveit-check`，预期真实规划检查通过；环境阻碍如实记录。
- [x] 更新直接装配示例和支持范围，核对路径、示例与 `git diff --check`。
- [x] 对完整改动做独立复核，修复实质问题并仅复测受影响契约。
