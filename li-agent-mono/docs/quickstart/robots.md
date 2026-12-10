# 机器人 quickstart

下列命令从仓库根目录运行，各场景选择一条路径执行。

## 环境准备

```bash
pixi install --locked
export LIA_HOME="$PWD/.lia"
pixi run --locked robotd --help
```

首次使用先完成安装。后续新终端也从仓库根目录运行，并按各段命令设置 `LIA_HOME`。

## 无硬件示例

该例只使用两关节 mock；`step()` 返回测量状态，不保证单步到达目标。

```bash
pixi run --locked python - <<'PYMOCK'
from inspect_robots.scene import Scene
from inspect_robots.types import Action
from lia_robots.robots.mock import MockEmbodiment

body = MockEmbodiment()
try:
    observation = body.reset(Scene("hold", "Hold the current pose"))
    result = body.step(Action(observation.state["joint_pos"]))
    body.stop()
    print(body.model.digest, result.observation.state_time)
finally:
    body.close()
PYMOCK
```

应打印模型 digest 和观测时间，随后退出并关闭本体，不留下设备或后台服务。

## robotd 与远程本体

完成环境安装后，终端 A 启动宿主并加载 mock：

```bash
# 终端 A
export LIA_HOME="$PWD/.lia"
pixi run --locked robotd daemon run --config data/robotd.yaml --robots mock
```

```bash
# 终端 B
export LIA_HOME="$PWD/.lia"
pixi run --locked robotd robot list
```

列表应出现 `mock`。在终端 B 运行一次保持动作：

```bash
pixi run --locked python - <<'PYREMOTE'
from inspect_robots.scene import Scene
from inspect_robots.types import Action
from lia_robots.core.paths import lia_home
from lia_robots.robots.remote import connect

endpoint = "unix://" + str(lia_home() / "run/robotd.sock")
with connect(endpoint, robot_id="mock") as body:
    observation = body.reset(Scene("hold", "Hold the current pose"))
    result = body.step(Action(observation.state["joint_pos"]))
    body.stop()
    print(body.model.digest, result.observation.state_time)
PYREMOTE
```

应打印模型 digest 和观测时间。需要继续尝试本页的录制示例时保留终端 A；全部完成后，在终端 B 停止实例：

```bash
pixi run --locked robotd robot stop mock
```

随后在终端 A 按 Ctrl-C 关闭 daemon。

## Isaac 双 FR3v2

| 装配 | 托管名称 |
| --- | --- |
| 左 Sharpa／右 G20 | `isaac_fr3_mix` |
| 双 Sharpa | `isaac_fr3_sharpa` |
| 双 Wuji | `isaac_fr3_wuji` |

需要适配 Isaac Sim 6.1 的 GPU 运行环境。模拟器与客户端使用相同 domain 和 localhost 设置；同域一次只运行一个使用默认端点的装配。以下完整例子选择 G20 装配：

```bash
# 终端 A
pixi install --locked
pixi install --locked -e isaac61
export ROS_DOMAIN_ID=84 ROS_LOCALHOST_ONLY=1 OMNI_KIT_ACCEPT_EULA=Y
export LIA_HOME="$PWD/.lia"
pixi run --locked robotd daemon run
```

终端 B 选择实例，robotd 自动带 GUI 启动 Isaac，等待本次 `ready.json` 后再构造本体：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked robotd robot start --config data/robotd.yaml --robots isaac_fr3_mix
pixi run --locked robotd robot status isaac_fr3_mix
pixi run --locked robotd robot logs isaac_fr3_mix --tail 30
```

GUI 需要 daemon 所在会话可访问显示器。命令、环境和就绪检查位于 `data/robotd.yaml` 的 `launches`；
输出目录为 daemon 为每次启动创建的 `LIA_LAUNCH_DIR`，具体路径见实例日志。
默认 CPU PhysX、RTX 相机；GPU 渲染不证明 GPU 物理或控制通过。需要 headless 时在注册命令中显式增加 `--headless`。
若已手动运行 Isaac，使用移除了该实例 `launch` 字段的托管配置，避免重复启动。

等待实例启动成功后，在终端 B 读取一次观测并保持姿态。此实例的 reset 会重置仿真场景：

```bash
pixi run --locked python - <<'PYISAAC'
from inspect_robots.scene import Scene
from lia_robots.core.paths import lia_home
from lia_robots.robots.remote import connect

endpoint = "unix://" + str(lia_home() / "run/robotd.sock")
with connect(endpoint, robot_id="isaac_fr3_mix", timeout_s=45) as body:
    observation = body.reset(Scene("hold", "Hold the pose"), seed=42)
    print("state_time:", observation.state_time)
    print("joint_pos:", observation.state["joint_pos"].shape)
    print("images:", {name: image.shape for name, image in observation.images.items()})
    body.stop()
PYISAAC
```

应看到 Isaac 窗口、52 维关节状态和相机图像尺寸。完成后在终端 B 停止实例，Isaac 随之退出：

```bash
pixi run --locked robotd robot stop isaac_fr3_mix
```

在关闭 daemon 前，可根据实例日志中的启动目录检查 `shutdown.json`；随后在终端 A 按 Ctrl-C。
切换其他装配时，先停止旧实例，再将启动和连接中的托管名称换成表中名称；关节维度随装配变化。

### 可选：进程内调用

先结束上面的托管流程。终端 A 自行启动模拟器：

```bash
export ROS_DOMAIN_ID=84 ROS_LOCALHOST_ONLY=1 OMNI_KIT_ACCEPT_EULA=Y
pixi run --locked -e isaac61 sim-run --output logs/robot-deployment/g20/run
```

看到模拟器就绪后，终端 B 运行：

```bash
export ROS_DOMAIN_ID=84 ROS_LOCALHOST_ONLY=1
export LIA_HOME="$PWD/.lia"
pixi run --locked python - <<'PYLOCAL'
from inspect_robots.scene import Scene
from lia_robots.robots.franka_lsharpa_rg20 import franka_lsharpa_rg20
from lia_sim.control import SceneControl
from lia_sim.episode import SceneEpisodes

with SceneControl() as control:
    body = franka_lsharpa_rg20(
        "data/robots/franka_lsharpa_rg20.isaac.yaml", setup=SceneEpisodes(control)
    )
    try:
        observation = body.reset(Scene("hold", "Hold the pose"), seed=42)
        print(observation.state_time)
    finally:
        body.close()
PYLOCAL
```

Python 退出后，在终端 A 按 Ctrl-C，确认输出目录中的 `ready.json` 移除并生成 `shutdown.json`。再次启动使用新的输出目录。
本例只检查启动与观测，设备动作与回合验收需单独进行。

## 真机准备

本体通过 ROS 连接外部驱动。`fr3_mix` 与 `fr3_wuji` 各有独立的整机 launch，驱动组合由机器入口维护，
设备身份与本体共用 `.real.yaml`。从仓库根目录准备依赖：

```bash
pixi run --locked ros-build
pixi run --locked camera-build
pixi run --locked hand-drivers-build
```

在工位终端启动对应机器，二选一；这些命令会连接真机并启动控制器和手部电机：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked ros2 launch lia_bringup fr3_mix.launch.py
```

Wuji 先将机械臂地址及手部序列号填入环境变量，再启动：

```bash
export LIA_HOME="$PWD/.lia"
: "${FRANKA_LEFT_DEVICE_ID:?请设置左臂 IP}"
: "${FRANKA_RIGHT_DEVICE_ID:?请设置右臂 IP}"
: "${WUJI_LEFT_SERIAL:?请设置左 Wuji 手序列号}"
: "${WUJI_RIGHT_SERIAL:?请设置右 Wuji 手序列号}"
pixi run --locked ros2 launch lia_bringup fr3_wuji.launch.py
```

变量须导出，使后续启动的驱动和本体进程均可读取。需要其他实例文件时追加 `robot_config:=/绝对路径/机器.real.yaml`，
并让本体使用同一文件。mix 沿用既有双臂 IP、Sharpa SN、G20 CAN 与双 435Le 配置。
Wuji 的相机配置已固定在 `data/robots/franka_wuji.real.yaml`：

| 角色 | 观测名 | 相机 | SN | RGB 尺寸 |
| --- | --- | --- | --- | --- |
| 头部 | `cam0` | Gemini 435Le | `CP4N5630008Z` | 1280×800 |
| 左腕 | `cam1` | Gemini 305 | `CV275610008G` | 640×480 |
| 右腕 | `cam2` | Gemini 305 | `CV2T661000EV` | 640×480 |

头部 RGB-D 使用 10 fps；三路在 0／6／9 秒错峰启动。头部同时启用对齐深度，`sensors.head_depth` 接收 `/cam0/depth/image_raw` 的 `16UC1` 毫米数据。
Wuji 三路相机独立运行；mix 保留原工位的硬件同步模式及其接线前提。

另一个终端使用相同 ROS domain 和环境变量，启动 Workbench 进程内实验，或通过 robotd 托管本体。
统一清单中的 `real_fr3_mix`、`real_fr3_wuji` 目前仍只连接外部驱动，不自动执行上述 launch。
两台工位均在驱动进程退出或控制器 spawner 失败时关闭整组进程；正常完成的 spawner 不触发关闭。

停止时先结束实验或停止 robotd 本体实例，确认设备停止，再在驱动终端按 Ctrl-C。
驱动启动成功不代表模型任务、安装标定或物理停止已通过现场验收。

标定使用[安装模板](../../data/calibration/installation.example.yaml)，文件须在本体进程所在机器可读；格式与模型语义见[模型与标定](../../lia-robots/README.md#模型与标定)。

当前 `lia-robots-calibration-tf` 和 `lia_scene_calibration` 的标定兼容入口指向已删除模块，不能用于发布新本体的标定 TF。旧 `extrinsics.json` 不能直接当成当前安装文件；场景几何和 world 定位不进入本体模型配置。

## 运动规划（当前 Embodiment 接口）

计算使用 `body.model` 构造 PyRoki 或 MoveIt，不连接设备、不执行轨迹。API、输入单位与限制见 [规划契约](../../lia-robots/README.md#运动学与规划)。

```bash
pixi install --locked
pixi run --locked python - <<'PYPLAN'
from lia_robots.core.motion import MotionLimits
from lia_robots.planning.pyroki import Pyroki
from lia_robots.robots.mock import MockEmbodiment

solver = Pyroki(MockEmbodiment().model)
trajectory = solver.plan(
    "arm", {"shoulder": 0.1, "elbow": -0.2}, [0.4, -0.7],
    limits=MotionLimits(velocity=0.5, acceleration=0.8),
)
print("duration:", trajectory.duration)
print("midpoint:", trajectory.sample(trajectory.duration / 2)[0])
PYPLAN
```

应打印轨迹时长和中间关节位置；程序完成后直接退出，没有连接设备或启动 robotd。

## 观测录制

先完成本页的 [robotd mock 启动](#robotd-与远程本体)，保留终端 A。在终端 B 记录 reset 和一次保持 step；SDK 自动创建唯一记录目录：

```bash
LIA_HOME=.lia pixi run --locked python - <<'PY'
from dataclasses import asdict
from inspect_robots.scene import Scene
from inspect_robots.types import Action
from lia_robots.core.paths import lia_home
from lia_robots.robots.remote import connect
import lia_workbench as wb
from lia_workbench.integrations.inspect import observation_data

with connect("unix://" + str(lia_home() / "run/robotd.sock"), robot_id="mock") as body:
    run = wb.init(project="hold", metadata={
        "robot_id": "mock", "model": asdict(body.model), "model_digest": body.model.digest,
    })
    try:
        try:
            observation = body.reset(Scene("hold", "Hold"))
            wb.log(observation_data(observation))
            wb.log(observation_data(body.step(Action(observation.state["joint_pos"])).observation))
        finally:
            body.stop()
    except BaseException:
        wb.finish(exit_code=1)
        raise
    else:
        wb.finish()
print(run.path, sum(1 for _ in wb.read_records(run.path)), "observations")
PY
```

应打印 `.lia/runs/` 下的原生 RRD 路径和 `2 observations`。然后执行 `pixi run --locked robotd robot stop mock`，在终端 A 按 Ctrl-C。
