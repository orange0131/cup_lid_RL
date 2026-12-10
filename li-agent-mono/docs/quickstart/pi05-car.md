# Pi05-car / Franka-Wuji 接入状态

核心 Policy、websocket client 和模型服务入口可以独立导入；实验由调用方组合。当前没有完整的 sim／real 测评命令。

输入输出、模型身份、54D 关节重排、三相机和来源时间跨度由 [Policy README](../../lia-policies/lia_policies/pi05_car/README.md)定义。当前本体为 `lia_robots.robots.franka_wuji.franka_wuji`，状态字段为 `joint_pos`；Policy 默认 `joint_position`，需要显式选择字段并对齐单位声明。

## 运行边界

模型服务不连接设备。目标链路是 Policy／Inspect 调用当前 Embodiment 或其远程代理，由本体连接 ROS 驱动；任务执行、记录和清理由调用方负责。`python -m lia_policies.pi05_car.server` 在外部模型环境启动定制服务；轻量客户端环境不包含 JAX 或权重。

## 真机接入状态

[`franka_wuji.real.yaml`](../../data/robots/franka_wuji.real.yaml) 的实例为 `car`，四设备身份由 `FRANKA_LEFT_DEVICE_ID`、`FRANKA_RIGHT_DEVICE_ID`、`WUJI_LEFT_SERIAL`、`WUJI_RIGHT_SERIAL` 提供；相机为头部 435Le（`cam0`）及左右腕 Gemini 305（`cam1`／`cam2`），SN 和尺寸由该实例文件维护。现场角色仍需与 Pi05 模型的训练安装核对。

设备入口保留在 [lia_moveit](../../ros2/src/lia_moveit/README.md)、[Wuji 驱动](../../ros2/src/vendor/wuji_hand_driver/README.md)和 `lia_bringup`。本体端点、身份、三路相机、控制频率及实测安装需核对。当前 `calibration_file` 为 null，不能由模板推断现场已标定。

本体独立接入见[机器人准备步骤](robots.md#真机准备)。恢复 Policy 集成后仍需另验模型推理间隙、54D 实际下发、反馈时效、停止与故障，再验证任务成功。
