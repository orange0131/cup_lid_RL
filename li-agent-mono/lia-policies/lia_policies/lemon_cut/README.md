# Lemon-cut policy

`MoveItLemonCutPolicy` 与 `PyrokiLemonCutPolicy` 共用切柠檬任务流程，每次返回一个绝对关节位置 Action，由 Controller 经 `Embodiment.step()` 下发。任务阶段与到位判断属于 Policy；感知、规划、手部映射和增益由调用方提供。核心不导入机器人包、Workbench 或 ROS。包入口 `LemonCutPolicy` 保留为 MoveIt 版别名。

## 使用接口

```python
from lia_policies.lemon_cut import MoveItLemonCutPolicy, PolicyData
from lia_robots.planning.moveit import MoveIt

motion = MoveIt(body.model, ros)

policy = MoveItLemonCutPolicy(
    body.info, data=PolicyData.load(),
    perception=perception, motion=motion, hands=hands, gains=gains,
)
```

PyRoki 版无需 MoveIt 服务，直接注入本地规划器和绝对运动限制：

```python
from lia_policies.lemon_cut import PyrokiLemonCutPolicy, PolicyData
from lia_robots.core.motion import MotionLimits
from lia_robots.planning.pyroki import Pyroki

policy = PyrokiLemonCutPolicy(
    body.info, data=PolicyData.load(), motion=Pyroki(body.model),
    limits=MotionLimits(velocity=0.5, acceleration=0.8),
    perception=perception, hands=hands, gains=gains,
)
```

示例限速单位为 rad/s、rad/s²，调用方按本体选择；各阶段再应用原 profile 的速度／加速度倍率，速度同时受 URDF 限制。此 Policy 要求速度和加速度均为标量，以覆盖单臂和双臂阶段；逐轴数组在构造时拒绝。底层规划器仍支持逐轴限制。

| 规划行为 | MoveIt 版 | PyRoki 版 |
| --- | --- | --- |
| 接近、抓取、抬升 | OMPL 接近；Pilz LIN 抓取／抬升 | IK 求终点，再做关节五次插值；不保证末端直线 |
| 双臂对齐 | `both_arms` 联合规划 | 两臂关节目标统一时间插值 |
| 碰撞 | 使用服务端 PlanningScene | 不检查自碰撞、环境碰撞或两臂相互碰撞 |
| 目标帧 | 使用配置中的输出帧，服务端解析 | 感知按模型的各臂基座帧输出，使用捕获时刻变换 |
| 录制轨迹 | 原始 CSV 逐点回放 | 同左 |

PyRoki 保留任务关节内缩量、相对起点的区间和已有 IK seed。IK 结果超出任务区间即失败，不重试约束 IK，也不自动切换到另一个后端。

`info.action_space` 须声明具名绝对关节位置；观测的 `joint_pos`（可通过 `state_key` 改名）与动作使用相同关节顺序。Policy 的 `action_horizon` 和 `replan_interval` 都为 1。

| 调用方依赖 | 方法与结果 |
| --- | --- |
| 感知 | `resolve(config, observation)` 返回当前目标位姿字典 |
| 规划 | `model.state()` 转换完整实测状态，`joint_limits` 提供位置区间；所选后端的 `plan(...)` 返回可 `sample(t)` 的具名轨迹 |
| 手部 | `resolve(hand, joint_names, positions)` 返回具名绝对目标字典与到位容差；本策略仅使用目标 |
| 增益 | `validate(profiles)` 检查能力；`apply(values, restore)` 设置增益；`restore()` 恢复 |

Sharpa 预设使用 rad；G20 原始预设为 20 槽，由调用方映射到设备的 16 个有效 count 通道。Policy 不解释设备线路或自行转换模型角度。

`reset(scene)` 开始新序列，`act(observation)` 推进任务。手部按 legacy 行为保持预设至配置时长结束，允许物体接触造成关节未完全到位；该阶段完成不代表抓取成功。手臂到位检查实测位置及相邻反馈估算的速度。录制轨迹按 CSV 的点间隔逐点消费，间隙保持目标；延迟时从实际下发时刻顺延后续点，不跳点或加速追赶，因此实际时长可能增加。动作 meta 保留原始 `point_time_s` 和实际 `playback_time_s`。规划轨迹按控制时刻调用 `sample(t)`，保留规划器的时间与导数。非活动关节保持上一命令。频率不足或反馈间隙超出默认 0.2 s 会明确失败。同步规划结束后取得新反馈，核对实测起点未漂移且与轨迹首点相符，再开始执行。

相邻观测可以重复来源时间戳：此时重复上一动作，不推进任务或重新估算速度。时间倒退仍会失败；设备反馈是否过期由本体检查。

`on_stage` 接收阶段开始和完成事件。`result()` 包含执行状态、已完成阶段及 `sequence_complete`；complete 动作保持目标，并在 meta 中设置 `request_stop=True`、`stop_reason="sequence_complete"`，由 Inspect 回合执行器结束回合。`physical_success` 为 `None`，实际切割成功由 Task／评分判断。

失败或取消后锁存状态，不再输出动作；同步感知／规划期间收到取消，返回后也不输出动作。调用方先停止本体，再调用 `policy.close()` 恢复仍有效的增益，并关闭自己创建的资源。重用时调用 `reset()` 并清空 Controller 的回合 store；增益未恢复时禁止重置。

## 数据与计算

| 源码 | 职责 |
| --- | --- |
| [data.py](data.py) | `PolicyData.load()` 与 `RecordedTrajectory`／`TrajectoryPoint`；读取 YAML 和 CSV |
| [policy.py](policy.py) | 顺序任务流程、逐点动作与实测反馈 |
| [planning.py](planning.py) | `resolve_targets()` 计算任务几何；`motion_target()` 选择目标、seed、活动链和任务关节区间 |
| [moveit.py](moveit.py) | MoveIt 版 Policy 和 OMPL／Pilz 请求 |
| [pyroki.py](pyroki.py) | PyRoki 版 Policy、目标输出帧和单／双链点到点请求 |
| [perception.py](perception.py) | 可选 ROS SAM3、位姿估计和 TF 适配 |
| [cut_trajectory.py](cut_trajectory.py) | 生成带时间的刀具位姿，逐点求解关节轨迹 |

[`config/four_cut.yaml`](config/four_cut.yaml) 保存四刀、推指／重抓与补充三刀参数；`data/` 中的两份 CSV 随 Git 和 wheel 分发。`PolicyData.load(path=None, *, data_dir=None)` 按配置文件所在目录解析 CSV 路径；`data_dir` 可按文件名覆盖数据位置。加载器只检查 CSV 列、有限数值和递增时间，不维护来源清单或历史哈希。

`planning.resolve_targets(config, center, center_frame, lookup)` 使用捕获时刻的具名帧变换，返回 4×4 位姿矩阵。两个 Policy 直接调用各自规划器，不要求外部实现任务专用 Motion 类。PyRoki 版复制配置中的 `lemon.output_frame`、`knife.output_frame` 为模型的左右臂基座帧，感知必须遵循传入配置；原始配置、物理目标和录制数据保持不变。

## 离线轨迹生成

[生成工具](tool/generate_cartesian_cut_trajectory.py) 负责 CLI 和 CSV。`--input` 取模板首行作为起点，`--urdf` 指定展开的机器人模型，`--output` 指定输出；只改写时间与右臂列，其余列保持模板首行值。`--base-link` 默认沿用原工具的 `lychee_root`，偏移和方向均在该帧中解释。

计算也可直接调用：

```python
from lia_policies.lemon_cut.cut_trajectory import CutParameters, generate_cut_path, solve_path

times, poses = generate_cut_path(start_pose, cut_orientation, CutParameters())
positions = solve_path(chain, times, poses, seed)
```

`CutParameters.cut_offsets_y` 给出各刀相对 Y 偏移，长度决定刀数；生成器保留五次平滑、锯切包络与分段采样。`solve_path` 沿用前一点作为 IK 初值，检查关节限位、速度和 FK 残差，不接触设备。内置 `KinematicChain.from_urdf(...)` 提供局部 FK／IK；核心不固定机器人名称、七轴维数或 CSV 列名。

CLI 的 `--cut-count`、`--cut-separations-y` 等选项装配这些参数；`--rate` 控制采样，`--speed-multiplier` 只缩放输出时间。生成参数不会从任务 YAML 自动推导。从仓库根目录查看参数：

```bash
pixi run --locked -e policies python \
  lia-policies/lia_policies/lemon_cut/tool/generate_cartesian_cut_trajectory.py --help
```

## 感知与现场接入

`perception.Perception(clock=..., use_sim_time=False, cancelled=..., on_event=...)` 在构造时才导入 ROS。
clock 提供 `now_ns()` 和 `id`；观测 `extra['clock_id']` 必须匹配，图像时间须来自同一 ROS 时钟。
捕获年龄按调用时的 clock 检查，不需要在感知等待期间读取本体；仿真须设置 `use_sim_time=True`。
每次感知使用新的请求 ID，目标变换使用图像捕获时刻；调用方负责 `close()`，
包括确认尚未结束的请求并停止 ROS 资源。取消等待抛出 `PolicyCancelled`。

SAM3 权重来自本地 `data/models/sam3/sam3.pt`，不随 Git 或 wheel 分发。实际运行还需现场 TF、手部映射与增益适配；MoveIt 版另需与本体模型一致的服务及 PlanningScene。PyRoki 规划本身不依赖 ROS，但内置感知适配仍使用 ROS。`lia_root` 和模型帧的关系必须由标定／TF 明确建立，不能用重命名代替。测试使用本地假本体、小型数值模型、假 ROS 通信和临时 CSV；离线计算与测试通过不代表现场链路已经接通。
