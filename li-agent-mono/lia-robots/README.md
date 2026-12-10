# lia-robots

每个本体是一个独立的 [Inspect Robots](https://docs.inspectrobots.org) `Embodiment`，并扩展以下接口：

- `clock`：观测与原生样本共用的时基（真机为 ROS 系统时间，仿真为 `/clock`）；
- `native_streams`：图像等高带宽数据的原生端点，供需要原生协议的订阅者使用；
- `model`：已套用安装标定的 URDF 与可求解运动链，任何进程都能据此构建 [`Kinematics`](src/lia_robots/core/kinematics.py)；
- `get_observation()`：独立读取最近观测，返回 `Observation`，无需传入 action；
- `stop()`：取消运动并原地保持，等到比停机更新的状态确认后返回，未确认则锁存故障；
- `route(source)`：把控制交给 `command_inputs` 中的原生关节命令流（如遥操 mapper），期间 `step()` 抛 `SafetyAbort`。

完整契约见 [`core/embodiment.py`](src/lia_robots/core/embodiment.py)。

## 职责边界

具体本体负责自身装配的运行行为，通过设备适配器复用协议与转换逻辑。

| 职责 | 默认归属 |
| --- | --- |
| 设备连接、动作执行、反馈与关闭 | 具体本体 |
| 规划器的选择、配置与生命周期 | 调用方 |
| 传输组合与设备连接配置 | 具体本体 |
| 控制准入与清理策略 | 具体本体及其本体侧会话服务 |
| 设备协议与单位转换 | 对应设备适配器，按需要复用 |

本体提供 `model`，调用方据此选择、配置和管理独立求解器。求解器只消费模型、状态和限制，不取得设备控制权或执行轨迹。
任务阶段和成功判断仍属于 Task／Policy。

[`teleop.gello`](src/lia_robots/teleop/gello.py) 只负责左侧 GELLO 关节输入和 PCsensor 踏板事件：复用指定 Gello 仓库的串口读取与标定，独占踏板，检查输入时效和丢包，不连接 Franka。按键码由配置明确指定；控制权切换和回合结束语义由调用方负责。串口被其他进程占用时拒绝连接，不终止原进程。

[`teleop.manus_sharpa`](src/lia_robots/teleop/manus_sharpa.py) 复用 Manus SDK 和指定已构建工作区的 Sharpa V4 重定向器，只发布 `/teleop/sharpa/left/target` 输入。输出为带 SDK 帧接收时间的 22 个具名左手 rad 目标；重复源帧、超过 100 ms 的计算结果不发布，非法数值或名称使进程退出。有限但越界的 V4 目标逐关节投影到现有硬件限位内，日志 `v4_target_limited` 记录原始值、采用值和修正量，`limited_frames` 累计修正帧数；不改变硬件限位或接管端的速度限制。V4 使用工作区现有的 Python 3.10 数值进程，不启动机械臂或 Sharpa 驱动。`teleop.gello_sharpa` 在接管客户端中订阅此输入，执行控制权和限位检查后才由本体发送硬件命令。

手套输入日志 `read_timeouts` 和 `max_frame_gap_ms` 分别记录 SDK 读取超时次数及相邻骨架接收间隔；`manus_frame_gap` 表示持续未读到新骨架，`phase=waiting_first_frame` 表示尚未收到左手首帧，`phase=streaming_gap` 表示已开始输出后出现间断。ROS 发布者存在只说明进程已创建话题，须实际收到目标才能判断输入就绪。缺帧时不重发旧目标或刷新其时间戳，客户端仍按 100 ms 时效拒绝陈旧输入。

输入进程在初始化 V4 和 SDK 前取得 `manus:integrated` 设备锁，退出时释放；所有入口须共用 `LIA_HOME`。配置 `dongle_serial` 时，还检查该 USB 接收器是否已被其他进程打开，被占用就报告持有者 PID 并退出，不启动第二个 SDK 或终止原服务。

## 源码组织

```text
lia_robots/
├── core/        # 契约与共用机制：Embodiment、Kinematics、Clock/Pacer、ROS 运行时与 Image 编解码、
│                # Telemetry、安装标定、设备锁、Hydra 配置格式
├── planning/    # PyRoki 点到点计算与 MoveIt 单臂／组合组规划
├── rpc/         # 共用二进制协议、Unix/WebSocket 传输与错误映射
├── daemon/      # robotd 进程托管与单本体会话服务端
│   ├── supervisor.py  # 多实例 worker 生命周期、连接路由与状态查询
│   ├── worker.py      # 子进程入口：构造具体本体、注入回合钩子并清理资源
│   ├── server.py      # EmbodimentServer：单本体调用、控制权、停止与失联清理
│   ├── config.py      # 实例配置解析与校验，跨进程传递配置值
│   ├── launch.py      # 通用命令启动、就绪检查与进程组清理
│   ├── client.py      # DaemonClient：实例管理与查询
│   ├── logs.py        # 运行日志、tail 与跟随游标
│   └── __main__.py    # robotd 对象命令与输出格式
├── robots/      # 本体实现：远程代理、mock 与三种双 FR3 装配
│   ├── remote/           # RemoteEmbodiment、connect；通过 RPC 调用托管本体
│   ├── devices.py         # 关节编解码：公开关节名、限位、驱动的 JointState 格式
│   ├── parts.py           # ROS 部件：TrajectoryArm、PositionHand、G20Hand、Camera，各自管理订阅、状态与下发
│   ├── sensors.py         # 图像、深度与六维力适配器：编码、单位、帧和来源时间
│   ├── ros_embodiment.py  # 由部件组成的 Embodiment：故障锁存、节奏、停机与遥操转发
│   └── dual_franka.py     # 双 FR3v2 装配与配置；各本体只声明两只手
└── resources/models/  # 装配 URDF；meshes/<部件>/[<侧>/]<link>.<ext>；LICENSES 汇总第三方许可
```

## 本体

| 插件名 | 装配 | 动作维度 | 实例配置 |
| --- | --- | --- | --- |
| `lia_mock` | 两关节平面臂，无设备 | 2，rad | 构造参数或[robotd 配置](../data/robotd.yaml)中的 `mock` |
| `franka_wuji` | 双 FR3v2，双 Wuji Hand 2 | 54，rad | [real](../data/robots/franka_wuji.real.yaml)、[isaac](../data/robots/franka_wuji.isaac.yaml)、[模板](../data/robots/franka_wuji.example.yaml) |
| `franka_sharpa` | 双 FR3v2，双 Sharpa Wave | 58，rad | [isaac](../data/robots/franka_sharpa.isaac.yaml)、[模板](../data/robots/franka_sharpa.example.yaml) |
| `franka_lsharpa_rg20` | 双 FR3v2，左 Sharpa Wave，右 LinkerHand G20 | 52，臂与左手 rad，右手 count | [real](../data/robots/franka_lsharpa_rg20.real.yaml)、[isaac](../data/robots/franka_lsharpa_rg20.isaac.yaml)、[模板](../data/robots/franka_lsharpa_rg20.example.yaml) |

进程内工厂 [`franka_single`](src/lia_robots/robots/franka_single.py) 提供单左 FR3v2 的七维 rad 本体，
使用 [real 配置](../data/robots/franka_single.real.yaml)，复用 `RosEmbodiment` 的控制、停止与独占机制。
其模型从既有 FR3v2 链中提取到法兰，不包含工具和工位安装变换；当前不注册 robotd 或 Inspect 插件。

`franka_single(..., with_cameras=False)` 构造仅关节观测的同一本体，供独立 Home 等无需图像的控制操作使用；不创建或等待相机订阅，控制权、设备速度、反馈时效与停止契约不变。

进程内工厂 [`franka_single_sharpa`](src/lia_robots/robots/franka_single_sharpa.py) 使用
[real 配置](../data/robots/franka_single_sharpa.real.yaml)，组合已有 `StreamingArm` 与 `PositionHand` 为
`left_arm_hand` 29 维 rad 控制组，模型只包含左臂及 Sharpa。`ArmHand` 在同一时间原点拆分并采样轨迹；
机械臂接纳首个命令后才开始发布手部目标，保留原有速度限制，超限拒绝且不重定时。
停止、故障及控制租期过期同时撤销手部时间线并请求两部件保持，手部终点与保持使用实测关节反馈确认。
`SharpaObservationSource` 被动读取两部件及相机，缺失或过期的手部状态不生成替代观测。

人工位置模式中，已确认的保持目标可由活动客户端调用 `renew_joint_target()` 续期。`ArmHand` 只续发原手部保持位置，不重发机械臂目标，也不改写初次指令的确认时间；要求手部反馈在 100 ms 内且相对保持位置偏差不超过 0.02 rad。停止、切换控制模式、提交人工运动或轨迹后撤销该保持续期目标。后台定时器不续发，因此客户端停止调用后，手部驱动的指令看门狗仍可停用设备。
此装配使用 30 Hz 模型控制周期，不注册 robotd 或 Inspect 插件。

`franka_single_sharpa_arm(...)` 从同一工位配置选取机械臂参数，复用七维 `franka_single` streaming 本体，
供独立 Home 使用。它只锁定机械臂，不创建手部或相机接口；Sharpa 的角度、驱动状态与命令通道不参与
此次回位。机械臂的限位、速度、反馈时效、控制租期及停止确认继续生效。

`franka_single_sharpa(..., recover_hand=True)` 显式启用一次启动恢复，供手部禁能后出现的小幅限位外位置使用。
`SharpaRecoveryHand` 在机械臂已请求保持后，将越界关节的目标设为限位内侧 `0.01 rad`，其他目标沿用实测位置。
单次纠正量不超过 `min(0.03, max_velocity / control_hz) rad`，要求新鲜的静止反馈；两帧不同来源时间的
实测值均在原始硬限位内、距目标不超过 `0.01 rad` 且速度不超过 `0.02 rad/s` 才确认恢复。
在最多 `2 秒` 的启动持位确认窗口内，适配器以 `30 Hz` 续发同一个已校验目标，覆盖机械臂确认等待，
避免既有 `0.5 秒` 命令看门狗在设备插值期间禁能手部。恢复确认完成、反馈陈旧、窗口到期或再次请求保持
会取消续发；窗口不因新反馈延长，不在后台续期模型控制会话。超时报告受限关节、位置误差、速度、反馈年龄、
限位外关节和发送次数。
这是目标位移限制，实际电机运动由既有 Sharpa 驱动执行。较大越界、陈旧反馈、运动中或未确认到位均失败，
后续停止不重复启动恢复；普通目标检查、持位容差、设备锁和驱动看门狗保持原契约。

单臂的 `arm_backend` 可选 `trajectory`（默认）或 `streaming_impedance`；`teleop_backend` 可选
`gello_impedance`（默认）或 `streaming_impedance`。后端选择与 GELLO 输入来源独立。
[`streaming_arm`](src/lia_robots/robots/streaming_arm.py) 负责命令身份、序号、停止确认和 100 Hz 轨迹采样，
机械臂侧 1 kHz 插值及阻抗计算在 ROS 控制器中执行。模型的时间原点与导数插值不重定时；
轨迹 `accepted` 需要首个采样命令回执，`succeeded` 需要末点与静止反馈。
`expo_intervention` 支持两条路径分别选择后端，同用 streaming 时以保持确认和新控制身份完成交接。

Streaming 遥操的 `submit_joint_target(target, velocity_limit=...)` 下发位置目标，
由原生控制器按时间生成速度、加速度和 jerk 受限的参考，速度上限不得超过本体的 `max_velocity`。
该模式不以单个控制周期的实测位置差裁剪机械臂目标，手部仍执行原有周期位移约束。
未指定 `velocity_limit` 时保留逐点位置命令的周期位移检查；`hold=True` 不接受该参数。
控制器须提供独立的 `ArmGoal` 订阅端点，否则在发送前拒绝执行。
`joint_target_feedback()` 返回七轴控制器的参考位置／速度、实测位置／速度、力矩、控制身份、序号与来源时间；
目标采用回执不代表已到达位置。设备侧参考生成、独立跟踪误差保护和参数由控制器包维护。

共享控制器管理器适配器在原有 4 秒响应预算内，对 `list_controllers` 只读查询丢失的响应最多重试一次。
重试前移除并取消旧请求；`switch_controller`、`load_controller` 和 `configure_controller` 的超时结果视为未知，不自动重发。
超时错误包含服务完整路径，便于区分控制器不可用和回包未收到。

`franka_single(..., control_mode="gello_impedance")` 为独立 GELLO 选择原生位置目标流，由 [`gello_impedance`](src/lia_robots/robots/gello_impedance.py) 适配 `left_gello_controller`。`submit_joint_target(target, hold=False)` 非阻塞下发受限位与周期位移约束的位置，`joint_target_applied()` 通过新的控制器反馈确认采用；应用租期到期请求保持并锁存故障。此本体不声明 `timed_trajectory`。连接时严格切换同一左臂的 effort 控制器，停止确认需实时目标回执与连续静止反馈；关闭时确认保持后恢复原轨迹控制器。其他工厂及默认 `timed_trajectory` 模式不受影响。

`control_mode="expo_intervention"` 由 [`franka_intervention`](src/lia_robots/robots/franka_intervention.py) 在同一装配中支持策略轨迹及上述原生目标流。`request_control_mode("gello" | "policy")` 要求调用方已确认保持，立即失效旧轨迹会话并发起非阻塞严格切换；`control_mode_ready()` 轮询回执。过渡期间及另一控制器拥有设备时拒绝提交命令。恢复策略需新建轨迹会话；reset／Home 准备与 close 先确认当前保持，再恢复策略控制器。切换结果未知时停止无法确认，不自动选择另一路运动。
同模块 `FrankaObservationSource` 只订阅关节与相机，用于不下发命令的观测／推理检查。

双 FR3v2 / 双 O30 的 [`franka_O30.config()`](src/lia_robots/robots/franka_O30.py) 提供配置加载入口，使用
[`franka_O30.example.yaml`](../data/robots/franka_O30.example.yaml) 模板；继承双 FR3v2 手臂端点，配置左右 O30 的状态与命令话题。
当前仅为配置骨架，尚无本体工厂、装配模型、O30 设备 codec 或 robotd / Inspect 注册，不属于上表已支持本体。

动作按 `left_arm`、`right_arm`、`left_hand`、`right_hand` 顺序排列各组全部关节，`state["joint_pos"]` 同序。
当前 ROS 本体的 `native_streams` 声明配置中的相机与传感器；关节状态由各部件订阅后组成 Observation。一次观测取各路最近样本，不保证所有设备同时采样。
真机与 Isaac 只在配置上不同：话题、设备身份与 `use_sim_time`。

```python
from inspect_robots.scene import Scene
from lia_robots.robots.franka_wuji import franka_wuji

body = franka_wuji("data/robots/franka_wuji.isaac.yaml", control_hz=10.0)
try:
    observation = body.reset(Scene("hold", "Hold the pose"))
    observation = body.get_observation()
    body.stop()
finally:
    body.close()
```

首次 reset 连接设备并等待状态、相机、控制器与命令订阅者。此例要求相应 Isaac 设备已经运行；不注入 `EpisodeSetup` 时，不重置仿真世界。

`get_observation()` 在成功 reset 后、close 前可用，复用 reset/step 的观测格式及数据有效性检查。
它不发送命令、不刷新动作保持超时、不推进控制周期，也不等待下一份传感器样本；重复读取可能返回同一图像及其原 `sample_id`。
读取可与 `step()`、`stop()` 并发，遥操路由期间也可用；调用方须将 reset/close 与读取串行化。
这是各路最近样本的快照，不保证各路同步，也不提供完整帧历史。

## 传感器观测

三个 Franka 工厂均接受 `sensors` 配置，键是观测中的名字。已有 `cameras` 配置继续提供 RGB 图像。
传感器名不能与相机重名，也不能使用 `joint_pos`。配置字段由
[`SensorConfig`](src/lia_robots/robots/sensors.py) 定义；[实例模板](../data/robots/franka_lsharpa_rg20.sensors.example.yaml)
展示深度及一个 Sharpa 指尖的 raw、deformation、wrench。模板尺寸和编码须按实际发布方填写，其他指尖按独立名字与话题配置。

真机 Sharpa 驱动须开启 `publish_tactile` 并实际提供相应指尖数据；本体适配器不生成物理触觉仿真。
Isaac 深度只可配置给实际提供 depth topic 的相机，不能直接套用模板的 uint16 格式和尺寸。
Sharpa 驱动原样转发 SDK F6，真机力／力矩尺度及坐标标定需要独立验收。

| kind／ROS 消息 | 配置 | Observation 位置与值 |
| --- | --- | --- |
| `image` 或 `tactile`／Image | `height`、`width`、`encoding` 为 `mono8`、`rgb8` 或 `bgr8` | `images[name]`，uint8，H×W×C；BGR 转 RGB，mono 保留单通道 |
| `depth`／Image | `height`、`width`、`encoding: 16UC1` 或 `32FC1` | `state[name]`，H×W×1；uint16 毫米或 float32 米 |
| `wrench`／WrenchStamped | 不配置图像尺寸与 encoding | `state[name]`，float64 `(6,)`，顺序 Fx、Fy、Fz、Tx、Ty、Tz，单位 N、N·m |

深度保留原数值，包括 0、NaN、Inf 等发布方的无效深度标记；不转为显示图，不截断为 uint8。
这是 Lia 使用 `StateField.dtype` 声明的数值扩展：Inspect 的 `images` 仍只放 uint8 图像；
消费 `state` 的 Policy 应按字段声明读取，不能假设所有字段都是关节向量或浮点数。
六维力要求 header 含坐标系，适配器不做坐标变换或估计缺失的力矩。发布方须提供 SI 单位。

每个传感器可配置 `frame_id`（非空时严格匹配）、`timestamp_source`（`publisher` 或 `sensor`，默认前者）
和 `max_age_s`（默认 0.5 秒，按本体来源时钟检查过去／未来偏差）。这些声明不改变 header 时间；
只有上游确实提供采样时间时才能写 `sensor`。现有 Sharpa ROS 驱动使用发布时间。
每次 reset 等待所有配置项的新样本；缺流超时，错误编码／尺寸／坐标系、过期样本或非有限六维力锁存 `EmbodimentFault`。
未声明 `sensors` 的实例不会增加等待条件。

`extra["sensors"][name]` 保存 `kind`、整数 `stamp_ns`、`clock_id`、`timestamp_source`、`frame_id`、
`encoding`（解码后的格式；六维力为空）和 `unit`。图像另有 `image_times[name]`；
`state_time` 取关节与所有数值传感器中最早的来源时间。各路独立时间用于判断样本是否重复、不同步或跨越时钟重置。
其中 `sample_id` 是一次接收样本的不透明身份：重复读取 latest 时不变，新接收消息时改变，即使时间戳相同；reset 和适配器重建也不复用旧身份。它不等于设备采样序号或坐标系 `frame_id`。修改图像像素的调用方必须移除原 `sample_id` 或提供新的派生身份。
本地与远程接口保留相同的字段、类型和值。通过封装后的 Observation 录制，见
Workbench 的[可选 Inspect 适配器](../lia-workbench/README.md#可选-inspect-适配)；记录器不订阅 `native_streams`。

## 执行语义

单左 `franka_single` 另提供进程内的可选 [`TimedTrajectoryControl`](src/lia_robots/core/trajectory_execution.py)，不改变 Inspect 的 `step()` 契约，也未扩展 robotd RPC。`begin_trajectory_control()` 在 reset 后取得排他的轨迹会话；`submit_trajectory(session, trajectory, start_delay_s=...)` 接收当前模型 digest 对应的 `core.motion.Trajectory`，按模型坐标映射回设备关节，默认一次提交多点 FJT goal；选择 streaming 时在本体侧按原时序采样发送。首点时间为 start delay，后续点保留原间隔。可选 `start_at_s` 指定本机单调时钟上的固定时间原点，由 ROS 适配器换算成消息 header 时间戳；只有显式指定原点时才允许零 start delay。提交时首点必须已开始且尚未过一个控制周期。Streaming 接续以已接纳轨迹在同一时刻的命令参考检查位移，首段或没有有效参考时以实测位置检查；变化须在一个周期的限速位移内。设备限位、纳秒时间顺序、段间平均速度与提供的速度值必须通过检查，超速拒绝，不自动重定时。

`TrajectoryStatus` 区分 submitted、accepted、succeeded、rejected、failed、cancelled 与 unknown，并保留提交和接受的单调时间；accepted 不是已到位。新提交替换旧 goal，迟到的旧接受回调只取消旧 handle，不覆盖当前状态。轨迹会话期间拒绝 `step()` 与 `route()`；调用方须周期调用 `renew_control_lease(session)` 刷新本体命令期限，读取观测与提交轨迹都不续期。stop、close 或超时使旧令牌失效；超时锁存故障，必须显式停止确认后重新取得会话。双臂本体没有启用此能力。

新轨迹会话在首次提交前的 `trajectory_status(session)` 返回 `None`，不会继承上一会话或 Home 停止后的取消状态。首次提交后继续报告当前执行状态，当前轨迹被取消仍属于执行失败。

`submit_trajectory(..., completion=TrajectoryCompletion(...))` 可为单条轨迹指定终点的逐关节位置／速度容差及额外等待秒数。容差按 `trajectory.joints` 排列，使用模型坐标单位；本体转换为设备坐标后，streaming 按新鲜反馈判定，FJT 映射到 `goal_tolerance` 与 `goal_time_tolerance`。省略时保留后端默认值；streaming 默认为 `0.005 rad`、`0.02 rad/s` 和额外 `2 秒`。等待终点期间仍须续期控制租期，失败仍请求保持。

Streaming 到位超时同时报告受限关节、有符号位置误差、控制器参考与终点的偏差、参考速度及控制器输出力矩（`effort`）。`static_bias_joints` 列出参考已到终点且参考／实测速度均在容差内、实测位置仍超差的关节，用于区分静态残差与参考尚未到位；它不确认残差的物理原因，也不放宽到位条件。停止清理保留已经终结的 `failed`／`succeeded`／`rejected` 状态，只将尚在执行的轨迹标为 `cancelled`。

- `step()` 只下发：手臂向 `FollowJointTrajectory` 发送单点目标，时长取控制周期与按 `max_velocity` 走完所需时间的较大者；手部发布 JointState 目标。不等 goal 接受或结果。
- 之后报告的拒绝、执行失败、状态解码错误、状态过期和 G20 故障都会锁存，下一次调用抛 `EmbodimentFault`，直到某次 `stop()` 确认。
- `stop()` 向手臂发送测量位置的保持目标并等其成功，向手部发布测量位置，再等所有组的状态时间戳达到停机请求时刻；`reset()` 每轮都经过它。手部 topic 不提供命令回执，当前确认只检查状态时间，不验证手部速度或到位误差，不能当作物理静止证明。
- 同一设备身份（`device_ids`，含相机序列号）在本机只能由一个本体持有。

`RosEmbodiment` 与三个双 FR3 工厂的 `hold_timeout_s` 默认 2 秒，必须为有限正数且大于一个控制周期
（`1 / control_hz`）。各关节组的命令期限使用 monotonic 时钟；有效 step 或原生路由命令刷新相应组期限，
读取观测不刷新。超时会撤销路由、请求保持并锁存 fault，后续动作拒绝；须显式 `stop()` 成功确认后清除，
不能将 watchdog 发起 hold 当作已停止证明。这是设备命令保持约束，与 MCP 控制会话 lease、robotd 心跳及单次运动期限分开。

每个 arm／hand 的配置可设置 `hold_tolerance`，为标量或「公开关节名 → 容差」映射，单位与该设备动作一致
（rad 或 count）；默认 0，映射未列出的轴也为 0。保持目标仅在容差内投影到合法边界，记录测量值和修正值，
不修改 Observation。超过容差则报告并锁存故障，仍尝试向其他组下发保持命令。普通 `step()`、遥操和设备命令
继续严格检查目标限位，不因保持容差而放宽。Isaac 实例对 rad 设备配置 `1e-6` 数值容差；真机须按设备测量误差配置。

`RosEmbodiment.hold_tolerances` 按公开关节名暴露实际设备保持容差，robotd 握手原样传给 `RemoteEmbodiment`；
未提供该可选元数据的本体按零容差处理。直接控制适配器用它规范化测量起点和未选关节的保持命令，保留原观测与调整记录；请求目标仍严格校验。

`contribute_guardrails(body.info.action_space)` 提供 Inspect `Approver`，调用方可接入执行循环。
它复用各设备的 `hold_tolerance`，在下发前将容差内的越界目标投影到合法边界；超差直接拒绝。
修正记录在 Action 的 `clamped` 和 `limit_adjustments` 中，不改原 Action 或 Observation，也不放宽设备命令检查。

## 设备协议

| 设备 | 公开关节名 | 线路格式 |
| --- | --- | --- |
| FR3v2 | `{left,right}_fr3v2_joint1..7` | 状态接受公开名或 `fr3v2_jointN`；控制走 JTC |
| Wuji Hand 2 | `l_` / `r_` 加官方模型 20 个关节名 | `{left,right}_finger{1..5}_joint{1..4}`，拇指到小指每指四轴 |
| Sharpa Wave | `left_` / `right_` 加 HAL 的 22 个关节名 | 无安装前缀的 HAL 名称 |
| LinkerHand G20 | `right_` 加 16 个有效控制名 | [SDK 2052625c](https://github.com/linker-bot/linkerhand-ros2-sdk/tree/2052625c4ec1278052b2fdfa6da5a64f729f4561) 的 20 槽，4 个保留槽填零；命令四舍五入为整数 count；`right_hand.info_topic` 须报告 `hand_joint=G20` 且故障全零 |

Wuji 与 G20 驱动以发布时间填写 header，没有采样时间，状态年龄只反映发布年龄。

## 模型与标定

`model.urdf` 来自 `resources/models/<robot_type>/robot.urdf`。`calibration_file` 指向实测安装数据（格式见
[模板](../data/calibration/installation.example.yaml)，须与 `robot_type`、`robot_id` 一致）时，每条变换写入两 link
之间的固定关节，或作为新叶子 link 挂上（如相机光学帧）；运动关节不可标定。`model.digest` 标识最终 URDF，
从别处加载模型的运动学后端须核对它。两条运动链为 `{side}_fr3v2_link0` 到 `{side}_fr3v2_link8`。

`model.resources` 是可跨进程传输的 ZIP 字节，条目名与 URDF 的 mesh／texture 文件引用一致。
具体装配在构造时读取并打包这些资源，缺文件直接报错；本地和远程模型携带相同内容，消费者无需访问生产机器的资源目录。
ZIP 条目可以含原有的 `../` 引用，消费者应按引用读取并映射到自己的安全目录，不直接解压条目路径。
当前装配的 STL／DAE 没有外部纹理依赖；不提供 mesh 内部引用的递归打包。
资源不改变 `model.digest` 的 URDF 身份；资源完整性由资源包自身的摘要标识。无外部资源的模型使用空字节。

手部位置控制不意味着已支持手指 IK 或碰撞规划。G20 使用未标定的 L20 替代几何，Wuji 腕部与相机安装仍需现场核验；仿真结果不代替真机标定与停止验收。

`model.coordinates` 保存设备适配器声明的公开关节到 URDF 关节的单位转换，随远程模型传输。
调用方通过 `model.state()` 将完整观测转换为模型状态，包括 G20 的 count → rad；它不裁剪测量值：

```python
labels = body.info.action_space.semantics.dim_labels
start = body.model.state(dict(zip(labels, observation.state["joint_pos"], strict=True)))
```

## 运动学与规划

`planning.pyroki.Pyroki(model)` 与 `planning.moveit.MoveIt(model, ros)` 均提供 `fk(chain, q)`、
`ik(chain, pose, seed)` 和 `plan(...)`。计算不连接设备、不执行轨迹；PyRoki 接受单个 Chain 名或多个不重叠 Chain 名的元组，MoveIt 使用 SRDF 组名。

```python
from lia_robots.core.motion import MotionLimits
from lia_robots.planning.pyroki import Pyroki
from lia_robots.robots.mock import MockEmbodiment

solver = Pyroki(MockEmbodiment().model)
target = solver.fk("arm", [0.4, -0.7])
trajectory = solver.plan(
    "arm", {"shoulder": 0.1, "elbow": -0.2}, target,
    limits=MotionLimits(velocity=0.5, acceleration=0.8),
)
q, velocity, acceleration = trajectory.sample(trajectory.duration / 2)
```

- FK/IK 向量按 `Chain.joints` 排列；位姿是 tip 在 base 中的 4×4 变换。IK 优先从 seed 搜索，
  验证位置误差 ≤ 0.1 mm、姿态误差 ≤ 1 mrad；数值失败不证明目标几何上不可达，也不保证全局最近解。
- `start` 必须给出全部独立、非 mimic 的 **URDF 关节名 → URDF 单位位置**，包括未运动的手和另一只臂。
  从观测构造时使用上述 `model.state()`。手属于完整状态，不加入手臂的规划组或输出轨迹。
  PyRoki 的单链 `goal` 是关节向量、具名 URDF 关节目标或 base 到 tip 的 4×4 位姿；多链目标必须是覆盖全部活动轴的 URDF 关节字典。MoveIt 支持具名关节目标和显式参考帧中的位姿。
- 两个后端均在构造时接受 `start_state_tolerance`：标量或「URDF 关节名 → 容差」映射，单位为相应 URDF 单位
  （rad／m）；默认 0，映射未列出的轴也为 0。例如 `Pyroki(model, start_state_tolerance={"left_thumb_IP": 1e-6})`，
  MoveIt 同样配置。共用预处理只修正容差内的起点副本，不修改传入状态；超差、非有限值和未知配置关节报错。
  此配置只处理起点，FK／IK 和目标限位仍严格检查；它独立于规划目标容差及设备的 `hold_tolerance`。
- `MotionLimits` 接受正的标量或按组排列的每轴绝对速度／加速度限制。PyRoki 用它计算时间；MoveIt 将其作为返回轨迹的验收限制，超限失败，不修改服务端时间。MoveIt 的速度上限始终不超过 URDF；显式速度限制还会收紧请求倍率，加速度限制用于结果验收。
- `Trajectory` 保存关节名、时间、位置、可选速度／加速度及模型 digest。`sample(t)` 返回位置、速度、加速度，时间范围外保持端点；只有位置时线性插值，有速度时三次 Hermite，有速度与加速度时五次 Hermite。`bounds(order=0)` 返回整个插值区间的逐轴最小／最大值，`order=1/2` 分别检查速度／加速度。
- `Trajectory.from_path()` 仍生成每个节点零速度、零加速度的五次轨迹；MoveIt 直接保留原生时间与导数，不在中间节点人为停稳或重新定时。
- `Trajectory.start_adjustments` 是不可变修正记录，含 `joint`、`measured`、`corrected`，也记录未运动关节的修正。
  轨迹从修正后的合法状态开始，不添加从越界测量值回到边界的运动段；执行调用方仍需检查实际起点与轨迹起点是否匹配。
- PyRoki 在链模型上求 FK/IK，使用关节直线路径生成空环境轨迹，**不做自碰撞或环境碰撞检查**。
  这是空环境点到点实现，不是 PyRoki 的整段避障优化器。
- PyRoki 的 `seed` 是单链位姿 IK 的初值向量，不替换实测起点；`joint_bounds` 是活动 URDF 关节的位置区间，与模型限位取交集，检查起点和终点。单调关节插值不会越出该区间。IK 解超出区间则失败，不执行约束 IK 搜索。
  `velocity_scale`、`acceleration_scale` 默认为 1，范围 `(0, 1]`；速度先取 MotionLimits 与 URDF 上限的较小值再缩放，加速度按 MotionLimits 缩放。多链返回一条统一时长的轨迹，各轴同步开始和结束；不代表协调避障。
- MoveIt 使用 `/compute_fk`、`/compute_ik` 和 `/plan_kinematic_path`，`ros` 由调用方持有。`namespace` 指定服务前缀，`move_group` 可指定参数节点全名。服务端 URDF 必须与 `Model.urdf` 字节一致，单链 SRDF 组须与 Chain 对齐；组合组由 SRDF 定义，如 `both_arms` 包含左右臂子组。
- 模型内的参考帧根据显式关节状态计算，不依赖现场关节 TF；模型外的帧须有正确的服务端 TF，不推测帧别名。独立 `ik()` 只计算运动学；规划内部的 IK 则使用服务端场景检查碰撞与请求的关节约束。
- MoveIt 使用服务端当前 PlanningScene 做规划，不创建、清空或覆盖场景。规划与带碰撞检查的 IK 发送完整关节位置并使用 `RobotState.is_diff=True`，保留场景中的附着物。场景、附着物与现场的一致性由调用方负责；规划结果不代表当前仍可执行。

MoveIt 的进阶调用仍是同一个 `plan()`，普通数值参数即可表达任务：

```python
from lia_robots.planning.moveit import MoveIt

solver = MoveIt(body.model, ros)
trajectory = solver.plan(
    "left_arm", start, target_pose,
    reference_frame="left_fr3v2_link0", target_frame="left_fr3v2_link8",
    pipeline="pilz_industrial_motion_planner", planner="LIN",
    velocity_scale=0.3, acceleration_scale=0.3,
    planning_time_s=5.0, attempts=1,
)
trajectory = solver.plan("both_arms", start, joint_goal, planner="RRTConnectkConfigDefault")
```

| 参数 | 含义 |
| --- | --- |
| `joint_bounds` | URDF 关节名到 `(lower, upper)` 的区间；作为路径约束发送，并检查返回轨迹的插值内部极值 |
| `seed` | 单臂位姿目标的具名 IK 初值；只影响求解，不替换实测 start。LIN 直接使用位姿目标，不接受 seed |
| `reference_frame/target_frame` | 位姿所在帧与链末端；单臂默认 Chain.base/tip |
| `pipeline/planner` | 默认 `ompl` 和服务端默认 planner；LIN 指定 Pilz pipeline 与 `LIN` |
| `planning_time_s/attempts` | 规划时间与尝试次数；默认 `timeout_s * 0.8` 和 1 |
| `velocity_scale/acceleration_scale` | `(0, 1]` 内的服务端速度／加速度倍率，默认 1；LIN 的倍率作用于笛卡尔限制 |
| `joint_tolerance/position_tolerance_m/orientation_tolerance_rad` | 目标关节／位置／姿态容差，默认 `1e-5`／`1e-4`／`1e-3` |
| `ik_timeout_s` | 规划内部的 IK 超时，默认 0.1 s |
| `limits` | 可选 `MotionLimits`，对原生轨迹的速度与加速度进行验收；需要返回完整导数 |

两个后端的 `joint_limits` 均返回模型中独立 URDF 关节的位置区间，供任务应用自身的内缩量。MoveIt 的单臂 LIN 与双臂关节联合规划分别支持，不提供双臂耦合直线规划。Pilz 的附加关节区间以返回轨迹检查为准，不能仅凭请求字段存在断言服务端执行了约束。

非法输入抛 `ValueError`，IK 无可接受解抛 `IKError`，规划失败抛 `PlanningError`，服务不可用或超时抛 `TimeoutError`。`timeout_s` 是每次 ROS 调用的墙钟上限，不是整个规划调用的总预算。

逐点执行调用方按自己的控制时刻读取 `trajectory.sample(t)` 并下发单个 Action；不需要将规划节点转成录制轨迹。单左本体的可选整段提交采用前述轨迹会话契约，其他本体仍逐点执行。

## 手部预设与增益适配

`robots.franka_lsharpa_rg20.HandPresets.resolve(hand, names, positions)` 将 Sharpa 的具名 rad 预设、
G20 的 20 槽 count 预设转换为本体具名目标和到位容差。复用设备 codec，剔除 G20 保留槽，
不对任务值做裁剪或重标定；目标仍由调用方经本体 step 下发。

`robots.gains.ControllerGains(ros, node, *, layout="jtc", timeout_s=5, on_event=None)`
使用标准 GetParameters／SetParametersAtomically 服务。`validate(profiles)` 只读检查参数存在且为非负 double；
`apply(values, restore)` 先保留恢复配置再原子写入和读回；`restore()` 成功后清除待恢复状态，
拒绝、超时或读回不符均抛异常。任务负责选择增益和恢复时机，适配器不停止设备或自动切换控制器。

任务参数使用 `gains.<joint>.p/d`；`layout="jtc"` 原样发送，
`layout="isaac"` 转成 `joint_gains.<joint>.stiffness/damping`，数值仍为 Nm/rad、Nm·s/rad。
调用方必须已持有对应本体控制会话，并选择实际支持这些动态参数的控制器节点；
参数不存在会在准备阶段失败，参数读回不等于已验收物理刚度。独立 ROS 连接由调用方关闭。
ROS 本体观测在 `extra["clock_id"]` 标识 `ros`／`ros_sim`，供同源捕获时间检查。

## 进程内与 robotd 托管

直接构造本体的方式继续保留。安装 `lia-robots[remote]` 后，也可以让 robotd 为每个实例创建独立子进程，
调用方使用同一 `Embodiment` 契约的代理：

```python
from inspect_robots.scene import Scene
from lia_robots.core.paths import lia_home
from lia_robots.robots.remote import connect

endpoint = "unix://" + str(lia_home() / "run/robotd.sock")
with connect(endpoint, robot_id="mock") as body:
    observation = body.reset(Scene("hold", "Hold the pose"))
    observation = body.get_observation()
    body.stop()
```

此例连接 `data/robotd.yaml` 的 `mock` 实例。网络连接可用 `ws://` 或 `wss://`。

`info`、`model`、`native_streams`、`command_inputs` 在连接后可读，连接不申请控制权、不连接设备。
首次 `reset()` 申请唯一控制权；托管本体成功 reset 后，其他会话可调用 `get_observation()`，无需申请控制权。
只读会话不自动连接或 reset 设备；竞争控制仍会得到 `ControlBusyError`。
`clock` 从该代理首次成功 reset 到 close 可用，使用本体来源时间，支持回退检测与墙钟超时。
客户端无需 ROS 或 Isaac；普通观测中的图像、dtype、关节顺序、时间戳和元数据通过二进制消息完整传递。
通过 `get_observation()` 预览不要求客户端安装 ROS；直接订阅原生端点仍须能访问声明的 ROS 域及网络。
RPC 默认 raw；服务端提供允许的能力列表，客户端选择 H.264（发送端软件／NVENC）或无损 XOR/zlib RGB 帧间传输，参数、生命周期和资源边界见 [图像传输](docs/image-transport.md)。
当前 RPC 版本为 2，包含模型坐标转换声明；升级时须同步更新客户端并重启 robotd／worker，不兼容版本 1。

`step()` 保持本体原有节奏，不等待设备到位；一次会话只允许一个普通调用在执行。
观测和时钟使用独立的有界读取线程池，不排在 step 的控制周期后面；读取容量耗尽时返回 `ControlBusyError`。
reset 开始后观测暂不可用，成功后恢复；有观测读取尚未结束时 reset 返回 `ControlBusyError`，避免跨回合混合数据。
`stop()` 有独立处理路径，取消尚未下发的控制；旧调用退出并完成停止前，不允许另一会话接管。
远程 `close()` 停止并释放自己的控制会话，保留常驻本体；只读会话关闭不影响控制者。
心跳失联或连接断开也会撤销控制并调用 stop。停止失败锁存服务端故障；无控制者时可由新连接显式
`stop()` 重试确认，成功后再 reset。通信超时会关闭会话并报告结果未知，不自动重试或重放动作。

[`data/robotd.yaml`](../data/robotd.yaml) 统一列出当前本体，实例文件仍使用前文的本体配置格式。例如：

```yaml
robots:
  isaac_fr3_wuji:
    config: robots/franka_wuji.isaac.yaml
    scene_reset: true
  mock:
    robot_type: lia_mock
```

映射键是 robotd 的托管名称，在同一 daemon 内唯一；`--robots`、客户端 `connect(robot_id=...)`、管理命令和 route 输出都使用这个名称。它可以与本体配置的 `robot_id` 不同：例如 `isaac_fr3_wuji` 托管的本体仍保留 `robot_id: isaac_wuji`。
本体 `robot_id` 用于 `info.environment_id`、标定匹配和仿真对象标识，托管改名不覆盖它。设备锁继续按 `device_ids` 仲裁，使用不同托管名称不能绕过设备独占。
文件路径相对 `robotd.yaml`。本体资源（如 `calibration_file`）仍在 worker 机器上解析，不随管理请求上传。
可选 `overrides` 合并本体配置，`scene_reset: true` 在子进程中注入 `lia-sim` 的回合重置钩子，
需要该 worker 环境安装 `lia-sim`。配置也可用 `robot_type: lia_mock` 声明不连接设备的 mock。

```bash
robotd daemon run
# 另一个终端
robotd robot start --config data/robotd.yaml --robots mock
robotd robot list
robotd client list
robotd route list
robotd robot stop mock
```

`daemon run` 在前台运行，可带 `--config` 同时加载实例；SIGINT/SIGTERM 关闭会话并停止 worker。
完整命令、表格／JSON 输出和日志跟随见 [robotd 使用方式](docs/robotd.md)。
运行目录统一由 `LIA_HOME` 指定，默认 `~/.lia`；默认 socket 为其下的 `run/robotd.sock`，
worker 与日志位于 `run/` 的独立子目录，设备锁位于 `locks/`。进程内与 daemon 使用同一 `LIA_HOME` 才共享设备锁。
显式 `--endpoint` 覆盖公共监听地址；Unix socket 权限为 0600，不覆盖已存在的 socket。
程序安装位置由所选 Python 环境决定，与 `LIA_HOME` 无关。
网络服务可用 `--token-file` 校验 Bearer token；TLS 用 `--endpoint wss://... daemon run --cert ... --key ...`。
Python 客户端对应传入 `token=` 与可选 `ssl_context=`；无凭据的网络监听应限制在可信接口。

robotd 主进程路由消息并管理 worker，设备锁仍由真实本体持有。查询从 worker 获取当前会话与控制者，
设备连接状态无法确认时显示 `unknown`。正常停止的实例可重新启动；停止与失败记录保留到 daemon 退出。
worker 故障会使旧代理失效，其他 worker 继续运行；当前不自动重启或恢复动作，也不把失败退出当作停止确认。
主进程退出时，worker 的监督管道关闭也会触发清理。
worker 自身崩溃后的设备停止仍取决于设备驱动，不能由 IPC 保证。

`robots.remote` 与 `daemon` 共用 `rpc` 的协议、传输和错误映射；`rpc` 不导入二者。
远程本体代理不依赖进程管理或具体本体工厂。
`RobotDaemon` 只管理 worker，具体本体和回合钩子在 worker 内构造。添加本体构造方式无需改动客户端或主进程路由。

### 注册运行依赖的启动命令

robotd 配置可增加 `launches`，实例通过 `launch` 引用命令。它属于托管配置，不属于本体配置；
直接构造 Embodiment 不读取或执行这些命令。以下 `my_cell` 表示部署方自己的 ROS launch 包：

```yaml
launches:
  drivers:
    command: [ros2, launch, my_cell, bringup.launch.py]
    cwd: ..
    env: {}
    startup_timeout_s: 300
    shutdown_timeout_s: 10
robots:
  real_fr3_mix:
    config: robots/franka_lsharpa_rg20.real.yaml
    launch: drivers
```

`command` 是非空 argv 列表，默认不经过 shell。需要变量展开或管道时显式使用
`[bash, -c, 'exec ...']`，或注册自己的脚本。`cwd` 相对 robotd 配置文件解析，省略时为该文件目录。
`env` 只覆盖启动命令及其就绪检查的环境，其他变量继承 daemon；不会修改本体 worker 的环境。
ROS domain 应在 daemon 环境统一设置。命令、工作目录、二进制和资源均须在 daemon 机器可用；
客户端只传解析后的配置，不上传脚本。能够调用管理端启动实例的用户也能够以 daemon 身份执行这些命令。

可选 `startup_probe` 也是 argv 列表：robotd 重复执行，退出码 0 表示就绪，非零表示继续等待；
启动命令退出或超过 `startup_timeout_s` 则失败。省略时只检查进程已经启动，本体仍负责自己的设备连接检查。
这不是持续健康检查。robotd 给命令和检查注入 `LIA_ROBOT_ID` 和本次唯一的 `LIA_LAUNCH_DIR`；
目录位于 daemon 的运行目录中，可存放就绪文件，daemon 正常退出时清理。重复启动不会复用旧目录。
Isaac 的 GUI 命令和就绪检查已注册在 [`data/robotd.yaml`](../data/robotd.yaml)。
其中直接声明 Python 模块和场景参数，Pixi 仅选择运行环境；查看启动方式无需追踪 Pixi task。

执行模块使用 Python 标准库 `subprocess.Popen`，不依赖第三方进程管理框架。
内部 `ManagedProcess.start()` 启动并等待就绪，失败时自行清理；
`poll()` 在命令运行时返回 `None`，退出时返回退出码，看护进程异常则报错；
`close()` 负责有界关闭进程组。worker 消费这三个操作，本体实现不接触启动器。

每个实例拥有自己的命令进程组；命名条目复用配置，不代表共享一个进程。
命令必须保持前台运行，不能自行 daemonize／脱离进程组。多个驱动由命令内部的 ROS launch 或脚本组合和监督。
worker 等待命令就绪后构造本体；关闭时先关闭本体和场景钩子，再对命令进程组发送 SIGTERM，
超过 `shutdown_timeout_s` 强制清理并报告失败。启动失败回滚本次新进程；
依赖命令意外退出会关闭本体并使实例失败，不自动重启。独立看护进程在 worker 消失时也会清理命令进程组，
但这不等于硬件已确认停止。

标准输出和错误进入 `robotd robot logs <ID>`。没有 `launch` 的实例继续连接外部运行的场景／驱动；
robotd 不探测或接管手动启动的进程。需要连接已有 Isaac 时，从所用配置的实例条目移除 `launch`。
Python 托管方可使用 `RobotInstance(..., launch=LaunchSpec(command=[...]))`；
`LaunchSpec` 和 `RobotInstance` 均从 `lia_robots.daemon` 导入。
嵌入宿主可从 `lia_robots.daemon` 导入 `EmbodimentServer`，用
`EmbodimentServer(body, robot_id=..., endpoint=...)` 托管已有本体；它在关闭时负责 stop 和 body.close。
同一包导出 `RobotDaemon`、`RobotInstance`、`DaemonClient` 和 `status`，供 Python 程序管理多实例宿主。
自定义本体应在短的命令下发区间使用 `core.control.command_guard()`，使停止能阻止延迟调用继续下发；
等待观测和控制周期时不持有此 guard。三个双 FR3 本体和 mock 已接入。
运动学和规划继续使用 `body.model` 构造独立求解器，不加入远程本体动作接口。

## 验证

```bash
pixi run --locked python -m pytest lia-robots/tests
```

测试用假 ROS 设备覆盖下发不阻塞、故障锁存、停机确认、G20 故障、遥操转发、设备锁、标定与全部实例配置。

## 尚未迁移

关节增益、二值 Wuji 手、双臂／远程整段轨迹提交、笛卡尔动作包装和 UR5e／UR10e 尚未接入；MoveIt 使用服务端规划场景，现场场景装配仍由调用方负责。当前计算后端为 PyRoki 与 MoveIt，没有 cuRobo。

UR Inspect entry point 和 `lia-robots-calibration-tf` 仍声明在包元数据中，但指向缺失模块；不能按注册条目推断支持。robotd 的构造允许集合目前仅含上表四种类型；任意外部本体可使用 `EmbodimentServer` 嵌入托管，不等于已支持任意 robotd 配置插件。

Workbench 已提供独立通用记录 SDK 与可选 Observation 适配；旧运行时接口仍未恢复，部分 Policy、benchmark、ROS 标定和 Sim 旧验收代码仍依赖已删除接口。
