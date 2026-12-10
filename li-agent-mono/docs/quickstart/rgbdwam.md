# RGBD-WAM / Franka-Wuji 实验

`workbench serve rgbdwam` 和 `workbench run rgbdwam` 使用进程内 `franka_wuji` 本体与本地 Wuji 模型 bundle。
实验通过 `get_observation()` 读取实测状态、头部 RGB 和对齐深度；本体继续采集三路相机。
54↔16 维二值手映射由实验代理完成，模型历史按执行步更新，相机不必严格达到 30 fps。

以下 Isaac 示例用于检查观测、推理、动作和记录链路。内置 `lemon_tabletop` 不是该权重的番茄采摘场景，
不能据此判定任务效果；匹配任务的场景需另行准备。模型输入约定见 [Policy 契约](../../lia-policies/lia_policies/rgbdwam/README.md#contract)。

## 环境与模型

所有终端位于仓库根目录，继承同一 `ROS_DOMAIN_ID` 和 `ROS_LOCALHOST_ONLY` 设置。
需要支持 Isaac Sim 6.1 和模型推理的 NVIDIA GPU；GUI 模式还需要可用显示器。
实验自行持有本体，同一设备不能同时被 robotd 或另一个实验占用。

```bash
pixi install --locked
pixi install --locked -e isaac61
pixi install --locked -e recording
pixi run --locked ros-sim-build
pixi run --locked -e recording workbench-web-build
```

默认模型目录为 `data/models/wuji_head_duet16d_20261013`。尚未下载时执行：

```bash
bash lia-policies/lia_policies/rgbdwam/tools/download.sh
```

下载要求可通过 SSH 访问 `user@192.168.10.202`；脚本的两个可选参数依次为源主机和本地目录。
模型运行依赖由根 Pixi `default` 环境提供，不使用 bundle 内的独立虚拟环境。
默认推理设备为 `cuda:0`。可先检查环境与本地模型入口，不连接设备：

```bash
pixi run --locked python - <<'PY'
from pathlib import Path
import torch

bundle = Path('data/models/wuji_head_duet16d_20261013')
assert (bundle / 'wuji_runtime.py').is_file(), '请先下载完整模型 bundle'
assert torch.cuda.is_available(), '当前 Pixi 环境无法使用 CUDA'
print('GPU:', torch.cuda.get_device_name(0))
print('bundle:', bundle.resolve())
PY
```

## 启动 Isaac

终端 A：

```bash
export LIA_HOME="$PWD/.lia"
export OMNI_KIT_ACCEPT_EULA=Y
pixi run --locked -e isaac61 python -m lia_sim \
  --robot-config data/robots/franka_wuji.isaac.yaml \
  --scene lemon_tabletop --output .lia/rgbdwam-isaac
```

等待本次启动生成 `.lia/rgbdwam-isaac/ready.json`。无显示器时增加 `--headless`，保留相机渲染。
实验默认将 `/cam0/depth/image_raw` 作为 `32FC1` 深度传感器传给本体，尺寸取自头部相机配置；
不需要在 `.lia` 中手写深度或采样配置。

## 从工作台运行

终端 B：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked workbench serve rgbdwam \
  --port 8088 --web-dir lia-hub/web/dist --stop-timeout 60 --videos \
  --project rgbdwam --name isaac-wuji \
  --param robot_config=data/robots/franka_wuji.isaac.yaml \
  --param bundle=data/models/wuji_head_duet16d_20261013 \
  --param max_steps=300 --param replan_steps=24 --param seed=42
```

打开 `http://127.0.0.1:8088`，点击准备。Setup 加载模型、构造本体并默认重置仿真场景，等待观测；
模型加载可能较慢。准备完成后点击运行，开始推理并下发动作。每次预测 32 步，示例执行前 24 步后重规划，
最多执行 300 步；推理耗时会延长实际运行时间。已准备好场景且不希望重置时添加 `--param reset_scene=false`。

默认指令为 `Hold the tomato bunch, pick off one tomato, and place it in the tray.`。
自定义 `instruction` 必须已有 bundle 缓存的文本嵌入，否则准备失败。
当前模型只消费头部 RGB-D，腕部画面用于记录与复核，不参与模型推理。

无需网页操作时，在仿真已就绪且没有其他实验持有本体的情况下直接执行：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked workbench run rgbdwam --stop-timeout 60 --videos \
  --project rgbdwam --name isaac-wuji \
  --param robot_config=data/robots/franka_wuji.isaac.yaml \
  --param bundle=data/models/wuji_head_duet16d_20261013 \
  --param max_steps=300 --param replan_steps=24 --param seed=42
```

## 查看结果与停止

运行产物在 `.lia/runs/<Run ID>/`。从工作台历史打开记录，可查看三路 RGB、原始深度、动作、实测反馈及
`rgbdwam_inference` 事件。原始数据为 `records.rrd`；`--videos` 在实验清理、记录关闭后异步生成
`review/videos/` 中的各相机与拼接 MP4，后处理状态见 `review/status.json`。

达到 `max_steps` 只表示执行结束，不表示采摘成功。先在页面点击停止，或对 `workbench run` 按 Ctrl-C，
确认停止与清理结果，再关闭工作台服务，最后在终端 A 按 Ctrl-C 关闭 Isaac。取消时可在模型推理尚未返回前
停止本体；`--stop-timeout 60` 是执行进程的清理等待上限。

## 运行真机（进程内模式）

RGBD-WAM experiment 直接创建并持有 `franka_wuji` 本体。不要用 robotd 启动 `real_fr3_wuji`；否则 robotd
和 experiment 会争用同一设备。如果该实例已经运行，请先停止它：

```bash
LIA_HOME="$PWD/.lia" pixi run --locked robotd robot stop real_fr3_wuji
```

robotd 可以继续托管其他机器人，但不参与下面的 RGBD-WAM 真机流程。

驱动和本体共用 `data/robots/franka_wuji.real.yaml`。在终端 A 和 C 中导出相同的
`FRANKA_LEFT_DEVICE_ID`、`FRANKA_RIGHT_DEVICE_ID`、`WUJI_LEFT_SERIAL` 和 `WUJI_RIGHT_SERIAL`，
值须与工位设备一致。相机身份及分辨率由该实例文件维护，启动准备见[真机准备](robots.md#真机准备)。

所有终端都从仓库根目录启动，设置 `LIA_HOME="$PWD/.lia"`，并使用同一个 `ROS_DOMAIN_ID`。

### 终端 A：启动设备和 ROS 驱动

确认两台 Franka 已解锁、FCI 网络可达，两台 Wuji 所在网卡已配置到对应子网，并保持急停可用。然后用一个
launch 启动双臂控制器、双 Wuji 手和三路相机：

```bash
export LIA_HOME="$PWD/.lia"
: "${FRANKA_LEFT_DEVICE_ID:?请导出左臂 IP}"
: "${FRANKA_RIGHT_DEVICE_ID:?请导出右臂 IP}"
: "${WUJI_LEFT_SERIAL:?请导出左 Wuji 手序列号}"
: "${WUJI_RIGHT_SERIAL:?请导出右 Wuji 手序列号}"
pixi run --locked ros2 launch lia_bringup fr3_wuji.launch.py
```

该入口从实例配置读取双臂地址、双手串号和三路相机身份。头部 Gemini 435Le 在 0 秒启动，
以 10 fps 发布 1280×800 RGB 和对齐深度；左右腕 Gemini 305 分别在 6 秒和 9 秒启动，发布 640×480 RGB。
错峰降低 Orbbec 全局设备锁的启动竞争，等待时间本身不证明相机就绪。
运行中的硬件进程退出或控制器 spawner 失败时，launch 会关闭整组进程；spawner 正常完成不触发关闭。

保持驱动运行。启动 experiment 前，以下接口必须可用：

- `/left/franka/joint_states` 和 `/right/franka/joint_states`
- `/left/left_arm_controller/follow_joint_trajectory` 和 `/right/right_arm_controller/follow_joint_trajectory`
- `/wuji/left/joint_states`、`/wuji/right/joint_states`、`/wuji/left/command` 和 `/wuji/right/command`
- `/cam0/color/image_raw`、`/cam1/color/image_raw`、`/cam2/color/image_raw` 和头部对齐深度话题

### 终端 B：检查 ROS 接口

列出 RGBD-WAM 需要的话题和 action：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked ros2 topic list | \
  grep -E 'franka/joint_states|wuji/.*/(joint_states|command)|cam[0-2]/(color|depth)'
pixi run --locked ros2 action list | \
  grep -E '/(left|right)/(left|right)_arm_controller/follow_joint_trajectory'
```

再检查头部 RGB 和对齐深度是否持续更新。把深度话题替换为现场实际值：

```bash
pixi run --locked ros2 topic hz /cam0/color/image_raw
pixi run --locked ros2 topic hz /cam0/depth/image_raw
```

按 Ctrl-C 结束每个频率检查。RGB 和深度必须具有相同的分辨率和光学 `frame_id`。深度编码使用 `16UC1`
时单位是毫米，使用 `32FC1` 时单位是米。

### 终端 C：启动 experiment

确认本终端已经设置与终端 A 相同的 `LIA_HOME`、`ROS_DOMAIN_ID` 和四个设备身份环境变量。

复制 [Wuji preset 模板](../../data/deployments/rgbdwam/wuji-presets.example.json)，再填写现场验证过的手部姿态：

```bash
mkdir -p .lia
cp data/deployments/rgbdwam/wuji-presets.example.json .lia/wuji-presets.json
```

仓库也提供 [FR3-Wuji 工位手势示例](../../data/deployments/rgbdwam/wuji-presets.fr3-wuji.example.json)，
取自 `192.168.10.6` 工位的 `.lia/wuji-presets.json`，包含左右手实际配置的 open／grasp 弧度值。
使用这组姿态时，将上面的复制命令替换为：

```bash
cp data/deployments/rgbdwam/wuji-presets.fr3-wuji.example.json .lia/wuji-presets.json
```

该示例适用于对应工位的 Wuji Hand 2 装配；更换手部或抓取对象时需重新核对姿态。

JSON 必须包含 `left` 和 `right` 的 `open`、`grasp` 数组。每个数组包含以下顺序的 20 个弧度值：

1. 拇指：`cmc_flex`、`cmc_abd`、`mcp`、`ip`
2. 食指：`mcp_flex`、`mcp_abd`、`pip`、`dip`
3. 中指：`mcp_flex`、`mcp_abd`、`pip`、`dip`
4. 无名指：`mcp_flex`、`mcp_abd`、`pip`、`dip`
5. 小指：`mcp_flex`、`mcp_abd`、`pip`、`dip`

手部驱动运行后，读取当前左右手的关节名称与姿态，按本体关节顺序映射后填写数组：

```bash
pixi run --locked ros2 topic echo --once --full-length \
  /wuji/left/joint_states
pixi run --locked ros2 topic echo --once --full-length \
  /wuji/right/joint_states
```

把模板中的所有 `null` 替换为有限数值，并分别在左右手上低速验证。每个值还必须位于本体声明的对应关节范围内；
不要直接把实验内的占位姿态用于真机。

实例已配置 `sensors.head_depth`，实验直接复用它。设置 preset 后启动工作台：

```bash
export LIA_HOME="$PWD/.lia"
export RGBDWAM_PRESETS="$(< .lia/wuji-presets.json)"

pixi run --locked workbench serve rgbdwam \
  --port 8088 --web-dir lia-hub/web/dist --stop-timeout 60 --videos \
  --project rgbdwam --name real-wuji \
  --param robot_config=data/robots/franka_wuji.real.yaml \
  --param bundle=data/models/wuji_head_duet16d_20261013 \
  --param reset_scene=false \
  --param "presets=$RGBDWAM_PRESETS" \
  --param max_steps=60 --param replan_steps=24 --param seed=42
```

如果现场深度使用 `32FC1` 或不同的分辨率，请同步修改实例的 `sensors.head_depth`。已有该键时，
`--param depth=...` 不会覆盖它。打开
`http://127.0.0.1:8088`，先点击准备。确认模型、本体和观测都已就绪，再点击运行。

头部相机为 10 fps 时，experiment 会复用最新帧，不需要额外建立连续 30 Hz 缓存。运行期间请留在设备旁，
保持急停可用，并监控机械臂、双手和相机状态。

### 停止

先在工作台点击停止，等待本体停止和记录关闭。然后在终端 C 按 Ctrl-C 关闭工作台，最后在终端 A 按 Ctrl-C
停止整组硬件驱动。达到 `max_steps` 只表示执行结束，不表示任务成功。请单独核验深度、手势、实际运动、
停止结果和任务结果；仿真链路运行不代表真机验收通过。
