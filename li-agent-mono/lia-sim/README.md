# lia-sim

`lia-sim` 管理世界、物体、物理时钟和模拟传感器。当前后端是 Isaac Sim 6.1；场景可独立运行，也可组合左 Sharpa／右 G20、双 Sharpa、双 Wuji 三种双 FR3v2 设备后端，向当前 Embodiment 提供 ROS 接口。

## 场景与配置

`SimulatorConfig` 定义运行配置，`scenes.py` 定义场景。内置 `empty`、`cube_tabletop`、`lemon_tabletop` 和 `ur_record_validation`；场景名不代表对应机器人后端已可用。

```bash
pixi run --locked python -m lia_sim --list-scenes
```

场景 YAML 与机器人实例分开选择。最小外部场景：

```yaml
name: drop_cube
entities:
  - name: floor
    size: [1.0, 1.0, 0.05]
    position: [0.0, 0.0, -0.025]
  - name: cube
    size: [0.05, 0.05, 0.05]
    position: [0.0, 0.0, 0.2]
    position_range: [[-0.1, 0.1], [-0.1, 0.1], [0.0, 0.0]]
    dynamic: true
cameras:
  - name: overview
```

实体支持 box、OBJ、USD、URDF；资产路径相对 YAML，可用 `package://lia_sim/` 引用包内资源。位置／尺寸为 m，姿态为 `orientation_wxyz`。USD／URDF 保留自身物理定义；box／OBJ 由场景配置建立刚体和碰撞。未知字段拒绝。

## 启动

Pixi 的 `isaac61` 环境承载模拟器；`default` 提供机器人客户端和 `SceneControl`。

`python -m lia_sim` 接受 `--scene`、可重复的 `--robot-config`、`--config`、`--seed`、`--headless`、`--no-cameras`、`--output`、`--duration`、`--build-only` 及 `physics_hz=120` 等覆盖。`sim-world` 是通用任务，`sim-run`／`sim-sharpa`／`sim-wuji` 选择相应实例；三个内置装配使用固定 ROS 端点，同域运行时须避免冲突。

[`data/robotd.yaml`](../data/robotd.yaml) 已直接注册三种装配的完整 GUI 启动命令；
`robotd robot start` 可以自动启动场景。注册和进程管理由 robotd 的[通用命令机制](../lia-robots/README.md#注册运行依赖的启动命令)完成，
Sim 仍提供独立 CLI 和就绪文件，不依赖 robotd。

默认物理设备为 CPU，`physics_device=cuda:0` 请求 GPU 物理；RTX 相机与物理配置分别记录。新输出目录中的 `ready.json` 表示本次场景就绪，不能用旧文件或服务先出现推断就绪。正常关闭保存 `shutdown.json` 并移除 ready。`--no-cameras` 时客户端也须使用相匹配的相机配置。

## 模拟设备与回合

本体工厂位于 `lia_robots.robots.<类型>`，真机与仿真使用同一接口；模拟器通过实例配置提供对应 ROS 端点。双臂使用原生 `FollowJointTrajectory`；Sharpa／Wuji 用 rad，G20 保留 16 个有效 count 控制、20 槽 SDK 线路协议。codec 位于 `lia_robots.robots.devices`，各插件显式选择设备，共用桥不按左右侧猜测手型。

`SceneControl` 提供 `reset()`、`reset_and_wait()`、`set_seed()`、`set_state()`、`step()` 和 `entity_state()`。`SceneEpisodes(control)` 可作为本体 `setup` 注入；本体先 stop，钩子重置世界并等来源时钟重启，本体再等待新状态与图像。钩子声明 reset／seed 能力，不在回合间切换整个世界；带 `Scene.setup` 的请求被拒绝。所有等待有墙钟截止时间。

robotd 的 `scene_reset: true` 在 worker 内创建该钩子，不跨进程传 Python 回调。

## 扩展与源码

新增场景使用 YAML。内置本体后端在 `robots/`；外部后端注册 `lia_sim.robot_backends`，名称与实例 `robot_type` 一致。factory 接收 `(config_file, runtime, output)`，返回有 `robot_id` 的对象，实现 `prepare/populate/cameras/control_spec/start/poll/reset/close/describe`。`control_spec()` 提供 ros2_control 的 prim、namespace 和 controller 配置。

场景与配置模块不要求安装 Isaac 或 ROS；选择设备后端时才加载其依赖。物理与传感器实现在 `isaac/`，回合与 ROS 控制在 `episode.py`、`control.py`。

任务成功属于 Task／Policy，仿真真值只供明确声明的评分使用。调用方可使用 Workbench 记录 SDK；上传和数据集出口尚未实现，本包不代为保存完整实验。

## 模型范围与验证

资产随包发布并保留来源和许可证。双手装配由 `tools/assemble_franka_hands.py` 生成；Sharpa 使用 wave_01，Wuji 使用 Hand 2 Beta 2 的参考安装，G20 使用未标定 L20 替代几何，腕部相机有占位变换。当前开启机器人重力补偿、关闭自碰撞，保留手与场景碰撞；接触任务须另验。

已迁移验证为 `validate.py` 与 `validate_g20_hands.py`。前者检查设备、图像和回合，后者检查 G20 装配全部手部控制。旧 `validate_robots.py`、`validate_ur.py` 仍调用已删除 Robot／规划接口，相应测试使 `sim-check` 不能视为全部已迁移。

UR5e／UR10e 插件及 `ur_record_validation` 资产保留，但 UR 后端依赖已删除的本体工厂和模型 API，安装 entry point 尚不可用。

`libero_isaac/` 保留 Panda 场景、相机和 OSC 实现；`tools/setup_libero_sources.py`、`import_libero_scene.py` 保留静态准备工具。完整 LIBERO worker／rollout 依赖缺失的 Workbench 传输和记录。
