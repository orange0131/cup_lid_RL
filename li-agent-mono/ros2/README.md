# Lia ROS 2 工作区

本工作区使用 ROS 2 Humble。根 Pixi `default` 与 `expo-ft` 环境分别提供 Python、编译工具、ROS 及库；不要混用其他环境的 Python、underlay 或 build／install 产物。设备控制与场景服务独立于 Workbench。

## 包与职责

| 包 | 职责 |
| --- | --- |
| [lia_bringup](src/lia_bringup/README.md) | 按工位直接组合机械臂、手和相机驱动，共用进程退出监督 |
| [lia_robot_description](src/lia_robot_description/README.md) | 双 FR3v2 固定装配、URDF／SRDF、参考安装 |
| [lia_sharpa_description](src/lia_sharpa_description/README.md)、[lia_wuji_description](src/lia_wuji_description/README.md) | 固定版本手模型、可组合 Xacro 和显示入口 |
| [lia_moveit](src/lia_moveit/README.md) | 官方 move_group、OMPL／Pilz、运动学和控制器配置 |
| [lia_moveit_isaac](src/lia_moveit_isaac/README.md) | 固定 Isaac 工位的外部 planning-only MoveIt 服务；与当前空环境计算器的边界分别说明 |
| [lia_franka_controllers](src/lia_franka_controllers/README.md) | 重力补偿、关节阻抗、JTC 叠加笛卡尔导纳 |
| [lia_interfaces](src/lia_interfaces/README.md) | Action／消息／服务定义；定义存在不表示服务已实现 |
| [lia_sam3_segmentation](src/lia_sam3_segmentation/README.md) | 文本单／多实例分割 |
| [lia_simple_pose_estimation](src/lia_simple_pose_estimation/README.md) | mask 与配准深度生成可见表面中心 |
| [lia_scene_calibration](src/lia_scene_calibration/README.md) | 标定兼容 shim 尚未迁移；桌面 CollisionObject 发布器源码独立保留 |

`src/vendor/` 保存 Franka、Orbbec、Sharpa、Wuji 和 LinkerHand O30 驱动／描述资料；其他 LinkerHand 驱动来自 `third_party` 子模块。真实手部反馈、安装外参和任务 TCP 不能用显示模型的合成关节状态代替。

## 构建

从仓库根目录执行：

```bash
pixi install --locked
pixi run --locked ros-build
```

`ros-build` 跳过 Orbbec，后者单独使用 `camera-build`；手驱动可用 `hand-drivers-build`。构建目录为 `ros2/build/pixi-humble`，安装到 `ros2/install/pixi-humble`；重新进入 Pixi 时由 `ros2/activate.bash` 加载 overlay。依赖和准确命令以 [pixi.toml](../pixi.toml) 为准。

`expo-ft` 工位使用 `pixi run --locked -e expo-ft expo-ros-build` 构建到独立的 `ros2/install/expo-ft`，重新进入环境后自动加载；`pixi run --locked -e expo-ft expo-hardware-check` 只检查包、导入和原生库，不打开设备。启动配置见 [pi0.5 工位 quickstart](../docs/quickstart/pi05-single-franka.md#驱动与外部模型)。

`expo-ft` 激活时固定 `ROS_DOMAIN_ID=43`；其他 ROS 环境继承调用方的 domain。测试按 diff 选择；`ros-check` 包含尚未迁移的标定兼容测试，不能宣称全套通过。控制器合成检查使用 `ros-sim-build` 后的 `ros-sim-controller-check`。

## 描述与 MoveIt

```bash
pixi run --locked ros2 launch lia_robot_description description.launch.py
pixi run --locked ros2 launch lia_robot_description description.launch.py robot_model:=lia_dual_fr3_sharpa
pixi run --locked ros2 launch lia_wuji_description display.launch.py side:=left use_rviz:=false
pixi run --locked ros2 launch lia_moveit moveit.launch.py use_fake_hardware:=true use_rviz:=false
```

描述／显示入口不连接硬件。MoveIt 的 `robot_model` 同时选择 URDF 和 SRDF；`external_joint_states`／`external_tf` 控制外部状态和 TF 接入。具体参数见包说明。官方轨迹执行服务不等于 Lia 已实现整段动作块提交。

## 设备与感知

`lia_bringup/fr3_mix.launch.py` 和 `fr3_wuji.launch.py` 分别维护两台真机的驱动组合，设备身份来自各自 `.real.yaml`。mix 保留双 435Le；Wuji 使用头部 435Le 和两个腕部 Gemini 305。Wuji 原生驱动入口和串号配置见[驱动说明](src/vendor/wuji_hand_driver/README.md)。机械臂真实 IP、控制器与反馈端点由 MoveIt／bringup 配置，Python 本体仅消费这些 ROS 接口。

SAM3 和简单位姿估计有独立入口：

```bash
pixi run --locked sam3
# 另一个终端
pixi run --locked simple-pose
```

需要有效相机、SAM3 权重及 GPU 环境；default 环境已声明 torch、SAM3 和相关依赖。mask、深度和 CameraInfo 必须对齐且使用正确来源时钟；位姿结果是可见表面中心、单位姿态和固定框，不是完整 6D 估计。节点参数与调用命令见各包说明。

`lia_bringup/perception.launch.py` 还组合尚未迁移的标定节点，因此不能作为完整感知链路的当前入口。旧 `data/configs/lemon_cut` 任务路径已不存在；当前现场资料在 `data/deployments/lemon-cut-real/`。

真实设备的安装、控制与停止必须单独验收。
