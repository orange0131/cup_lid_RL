# Lemon-cut Workbench 实验

`workbench serve lemon_cut` 已提供 `franka_lsharpa_rg20` 实验入口，装配感知、所选规划器、手部映射和增益，
经 Inspect Controller／Embodiment 逐点下发。完整配置见 [Workbench 实验接口](../../../lia-workbench/README.md#lemon-cut-实验配置)，
任务参数与后端能力见 [Policy README](../../../lia-policies/lia_policies/lemon_cut/README.md)。
下述实验命令要求现场服务已就绪；当前完成的是软件契约验收，尚未做完整现场切割验收。

## 运行前提

- 所有终端位于仓库根目录，使用同一 `ROS_DOMAIN_ID` 和 `LIA_HOME`。
- 驱动／Isaac 已提供实例 YAML 中的状态、动作、相机和 G20 信息端点。
  实验在进程内持有本体，不通过 robotd；同一设备不能另被 robotd 或实验占用。
- SAM3 和深度位姿服务已启动，具备同次捕获的 RGB、配准深度、CameraInfo 和 TF。
  仿真感知服务必须设置 `use_sim_time=true`；不能直接沿用默认墙钟参数。
- `lia_root`、`lemon_tabletop`、相机和左右臂基座之间的变换已标定；
  PyRoki 也需要这些变换，不能将帧改名或发布单位变换来代替标定。
- MoveIt 版另需与本体模型一致的 MoveIt 服务、OMPL／Pilz 和 PlanningScene；
  PyRoki 版无需该服务，但不做碰撞检查，也不保证末端直线。

## 加载轨迹

两份 CSV 已包含在 `lia-policies/lia_policies/lemon_cut/data/`，在仓库根目录执行以下命令确认可读取，不连接设备：

```bash
pixi run --locked -e policies python - <<'PY'
from lia_policies.lemon_cut import PolicyData

data = PolicyData.load()
print(len(data.trajectory.points), len(data.post_push_trajectory.points))
PY
```

使用其他目录时传入 `PolicyData.load(data_dir="/path/to/trajectories")`。SAM3 权重由感知服务加载，不属于 Policy 数据加载步骤。

## Isaac 实验

先按[本体部署](../robots.md#isaac-双-fr3v2)准备仿真依赖。终端 A 启动场景和设备：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e isaac61 python -m lia_sim \
  --robot-config data/robots/franka_lsharpa_rg20.isaac.yaml \
  --scene lemon_tabletop --output .lia/lemon-cut-isaac
```

等待 `.lia/lemon-cut-isaac/ready.json`。SAM3 权重通过环境变量
`LIA_SAM3_CHECKPOINT` 指向本地 `sam3.pt`；终端 B 启动分割服务：

```bash
: "${LIA_SAM3_CHECKPOINT:?请先设置为本地 sam3.pt 的绝对路径}"
pixi run --locked sam3 use_sim_time:=true color_image_topic:=/cam0/color/image_raw
```

终端 C 启动深度位姿服务，使用 Isaac 发布的 CameraInfo 话题：

```bash
pixi run --locked simple-pose use_sim_time:=true \
  depth_image_topic:=/cam0/depth/image_raw camera_info_topic:=/cam0/camera_info
```

两个服务使用各自包内的默认配置与上述启动参数，无需在 `.lia` 中准备 YAML。
完成前述 TF 准备后，终端 D 启动 PyRoki 版工作台：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e recording workbench-web-build
pixi run --locked workbench serve lemon_cut \
  --port 8088 --web-dir lia-hub/web/dist --stop-timeout 60 \
  --project lemon-cut --name isaac-pyroki \
  --param robot_config=data/robots/franka_lsharpa_rg20.isaac.yaml \
  --param planner=pyroki --param 'pyroki={"start_state_tolerance":0.01}' \
  --param 'policy={"max_observation_gap_s":0.5,"arrival_timeout_s":15}' --param max_steps=50000 --param seed=42
```

打开 `http://127.0.0.1:8088`，点击准备。Setup 会重置仿真、检查增益参数并等待新状态，
此时不会开始任务动作；点击运行后开始感知与执行。示例允许反馈间隔最大 0.5 秒，超出时停止。默认 30 Hz，两份 CSV 的名义时长约 283 秒；逐点下发遇到延迟会顺延，实际回放可能更久，
抓取、对齐和等待另计。Isaac 手部保持和示例规划起点采用 0.01 rad 的边界容差，容差内只修正命令／规划副本，原始反馈仍保留。已自行准备场景且不希望 reset 时添加 `--param reset_scene=false`。

MoveIt 已就绪时将 `--param planner=pyroki` 替换为 `--param planner=moveit`。
如服务在命名空间内，可添加 `--param 'moveit={"namespace":"/planning"}'`，名称按实际部署填写。

如需立即运行、不经过网页准备／运行按钮：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked workbench run lemon_cut --stop-timeout 60 \
  --project lemon-cut --name isaac-pyroki \
  --param robot_config=data/robots/franka_lsharpa_rg20.isaac.yaml \
  --param planner=pyroki --param 'pyroki={"start_state_tolerance":0.01}' \
  --param 'policy={"max_observation_gap_s":0.5,"arrival_timeout_s":15}' --param max_steps=50000 --param seed=42
```

完成后在历史查看 `lemon_cut_result.sequence_complete`、增益恢复和 stop 确认。
`physical_success=None` 表示未做切割评分；步数上限或取消不能当作完成。
当前 Isaac 实例将 cam0、cam1、cam2 纳入每步观测和 原生 RRD 记录；overview 是仿真单独发布的外部视角，不属于本体观测。
关闭时先停止 Workbench 本次实验，确认清理结果，再关闭感知／规划服务，最后在终端 A 按 Ctrl-C。

<a id="real-deployment"></a>

## 真机部署资料

[`data/deployments/lemon-cut-real/`](../../../data/deployments/lemon-cut-real/) 保留场景参数、规划环境参考、原始标定和来源校验信息；[`franka_lsharpa_rg20.real.yaml`](../../../data/robots/franka_lsharpa_rg20.real.yaml) 保存本体设备端点。该目录没有可执行的任务请求或驱动启动配置，规划环境参考须显式配置到 MoveIt PlanningScene，不能作为普通 YAML 直接传给规划器。

真机实验选择该实例文件，并显式配置 `gains.node`，例如
`--param 'gains={"node":"/left/left_arm_controller","layout":"jtc"}'`。
该节点必须实际支持任务使用的动态 `gains.<joint>.p/d` 参数；其他控制器的 `k_gains/d_gains`
不能靠改节点名兼容。缺少参数会在准备阶段失败。真机不执行仿真 reset。

设备驱动与控制器见 [ROS 工作区](../../../ros2/README.md)。当前 `lia_scene_calibration` 的安装／legacy TF 入口不可运行；
旧 `extrinsics.json` 与当前 `calibration_file` 格式不同。恢复现场 TF 后仍需核验机器人模型、帧、时钟、
测量外参、实际增益与停止，再验任务阶段。不要用未标定参考几何修改原任务值来补偿后端差异。
