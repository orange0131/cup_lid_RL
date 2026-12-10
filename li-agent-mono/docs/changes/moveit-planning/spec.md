# MoveIt 规划与 Lemon-cut 接入

## 目标

调用方创建 `MoveIt(body.model, ros)` 并直接传给 `LemonCutPolicy`。Policy 根据任务阶段表达目标和约束，MoveIt 封装负责模型映射、ROS 消息和规划结果，Controller 继续经 `Embodiment.step()` 逐个下发 Action。调用方无需实现理解 lemon-cut 阶段的 Motion 类。

配置、标定、CSV 数值和来源时间约定保持不变。Policy 测试使用本地假本体与假规划器，不导入 `lia-robots`。真实服务检查使用隔离命名空间，不启动控制器或设备。

## 设计依据与取舍

Jeff Dean 与 Sanjay Ghemawat 的 [Performance Hints](https://abseil.io/fast/hints.html#api-considerations) 建议将实现变化藏在小接口后，并谨慎增加接口承诺。这里的具体设计是我们对这些原则的应用，不是作者对本项目的建议。

三种做法中，采用扩展现有 MoveIt 模块：

- Policy 直接构造 ROS 请求会把消息、名称映射和服务处理散入任务。
- 新增通用请求框架及逐后端转换器会再次增加调用层，并迫使 PyRoki 暴露并不支持的能力。
- 保留 `plan(group, start, goal, ...)`，只增加任务实际使用的关键字参数；MoveIt 内部封装完整计算。PyRoki 保留自己的点到点能力。

MoveIt 原生提供 planning group、pipeline、planner、目标与路径约束。[Humble Pilz](https://moveit.picknik.ai/humble/doc/examples/pilz_industrial_motion_planner/pilz_industrial_motion_planner.html) 通过同一个规划服务提供 LIN，并返回带时间及导数的关节轨迹。沿用这些语义，不另造任务规划协议。

## 接口

`MoveIt.plan(group, start, goal, *, limits=None, pipeline="ompl", planner="", joint_bounds=None, seed=None, reference_frame=None, target_frame=None, planning_time_s=None, attempts=1, velocity_scale=1., acceleration_scale=1., joint_tolerance=1e-5, position_tolerance_m=1e-4, orientation_tolerance_rad=1e-3, ik_timeout_s=.1)` 返回 `Trajectory`。

- `group` 是 SRDF 规划组，可为单臂或包含多个已声明 Chain 的组合组；Chain 继续表示串联运动链，不将双臂伪装成一条链。
- `start` 是完整独立 URDF 关节状态，仍通过 `model.state()` 从设备状态转换。
- `goal` 是具名 URDF 关节目标、按组顺序排列的向量，或 4×4 位姿。位姿的参考帧和末端由 `reference_frame`、`target_frame` 指定；单链默认 base/tip。
- `joint_bounds` 是具名关节区间，发送为路径约束，且检查返回轨迹的插值区间。不得只检查路径节点。
- `seed` 是位姿目标的具名 IK 初值，只改变求解初值，不替换实测规划起点。带 seed 的 OMPL 先请求带约束的 IK，再规划至关节目标。LIN 直接使用位姿目标，不经过关节目标改写。
- planning time、attempts、pipeline、planner、速度及加速度倍率与容差明确传给服务。`limits` 保留原每轴绝对限制：用于结果验证，不重新定时；不满足就失败。速度始终不超过 URDF 上限；显式速度限制还会收紧请求倍率。
- `joint_limits` 提供模型中的具名位置区间，供 Policy 应用任务规定的内缩量。封装不解释任务阶段、抓取参数或工具偏移。

ROS 请求和响应在 `planning/moveit.py` 内转换一次。不存在 MotionAdapter、请求注册表或第二套任务阶段。

## 轨迹

`Trajectory` 保留 `joints/times/positions/model_digest/start_adjustments`，增加可选的 `velocities/accelerations`。`sample(t)` 仍返回位置、速度、加速度；有位置时线性插值，有速度时三次 Hermite，有速度与加速度时五次 Hermite。原 `from_path()` 显式提供零导数，保留原停稳轨迹行为。

MoveIt 的时间与导数原样保留，仅按名称重排列。拒绝缺列、非有限值、乱序或重复时间、错误起点、错误目标及越界结果。已有的起点容差修正记录保留，不修改测量和目标。时间范围外保持端点。

Policy 对规划轨迹按当前控制时刻调用 `sample()`，保留实测起点、到位、速度和取消检查；CSV 使用原有逐点回放，绝不将规划节点假装成录制点，也不重采样 CSV。

## 场景与能力

MoveIt 使用调用方配置的服务端 PlanningScene，不再强制要求空场景；不创建、清空或覆盖场景。规划与碰撞 IK 使用完整具名关节位置和 `RobotState.is_diff=True`，保留服务端附着物。碰撞判定由服务端完成，失败原样报告。场景配置、TF、附着物及其与现场的一致性属于装配方，不新增场景 DSL。

Pilz 的附加路径约束不能仅以“请求里已填写”视为生效；客户端还检查实际返回轨迹的关节区间。单臂 LIN 与双臂关节联合规划分别验收，不声称提供双臂耦合笛卡尔直线规划。

`lia_root` 与模型根帧的现场关系须由现有 TF／标定明确建立，不静默重命名或修改任务值。

## 验收

- 原点到点、模型一致性和起点修正检查保持通过；新增轨迹导数保留、内部极值与非均匀时间测试。
- 假 ROS 服务验证原生请求：单臂关节／位姿、seed、具名帧、路径约束、LIN、双臂组合组、参数和完整起点。
- 错误响应、未运动关节被改变、关节列乱序、轨迹越界与无效时间均有针对性测试。
- 隔离原生 MoveIt 验证 OMPL、Pilz LIN、双臂关节目标；LIN 用 FK 检查沿线运动，保留规划时间和导数。
- Policy 测试直接消费假规划器的 `sample()`，覆盖完整阶段、录制点不变、非活动关节保持、规划漂移、取消和失败。
- 文档给出直接装配示例，明确原生规划通过与真实 lemon-cut 任务通过的区别。

实施步骤见[计划](plan.md)。
