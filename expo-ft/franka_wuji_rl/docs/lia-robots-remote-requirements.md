# Lia remote 环境与验证

当前方案已改为训练侧对齐 Lia 的版本要求，不再要求其他 agent 提供 Python 3.11 / websockets 13.1 兼容客户端。改动仅位于 `franka_wuji_rl/`，原 EXPO-FT 和 li-agent 源码保持不变。

## 环境与源码

| 项目 | 当前约束 |
| --- | --- |
| Python | >=3.12,<3.13；目录内 `.python-version` 选择 3.12 |
| Lia | `lia-robots[remote]`，来自 li-agent 提交 `508a519ecb54fe27fb6f48845cbf4c0bba62edae` |
| 源码准备 | `git archive` 固定提交的 `lia-robots/` 到 `vendor/lia-robots/`，详见上级 README |
| websockets | >=15,<18；具体版本由 `uv.lock` 固定 |
| NumPy / Inspect | 1.26.4 / 0.59.0 |
| 安装方式 | 标准 uv 解析并构建安装，没有 `--no-deps` 或源码路径注入 |

`remote` extra 会安装完整 lia-robots 分发包、模型资源、基础依赖 Hydra/SciPy 和远程所需的 msgpack/websockets。它不会启用可选的 PyRoki，也不要求安装机器人工作站的 Pixi 环境、ROS 或设备 SDK。训练 extra 另行提供 OpenPI/JAX/Torch 等。

在线训练不使用 RLDS；OpenPI 的 DroidRldsDataset 已在初始化时延迟导入 TensorFlow/dlimp，故新项目移除了原先不必要的 TensorFlow 2.15 / RLDS 依赖。没有为升级 Python 修改模型算法或原 EXPO-FT 文件。

## 验证边界

已在 Python 3.12.13、lia-robots 0.1.0、websockets 17.3 下完成安装；完整训练环境的 `uv pip check` 通过。JAX 0.5.3 / Torch 2.7.1 保持既有训练版本，CPU模式下 `franka_wuji_rl.runtime` 与 Lia remote 导入成功，未加载 TensorFlow。21项测试通过，包含下面的跨进程 RPC 验证。

- 环境实际安装后检查 `lia_robots.robots.remote.connect` 导入和 `uv pip check`。
- `tests/test_remote.py` 在独立进程启动真正的 Lia EmbodimentServer，测试本体提供54D状态、三路RGB、来源时间和关节名称；GPU侧同一 RobotClient 使用真正的 RemoteEmbodiment 连接它。
- 测试覆盖 connect → reset → step → stop → close，54D关节重排、动作目标与实测状态分离、图像/时间保真、关闭客户端后服务继续接受连接。
- 这是通信和接口验收，不是 ROS 驱动或真机运动验收。真实机器人网络、控制频率和停止行为仍需在部署现场验证。
- 完整训练依赖解析与导入检查不等于两卡模型加载/更新成功；两GPU的 `--check-model` 是单独的部署步骤。

## 职责

本地 robotd 拥有机器人、控制节拍与失联停止。GPU端负责逐步调度、Pi05推理、Q与策略更新、reward/done、任务复位协调和轨迹回放。奖励不要求 lia-robots 提供。

RemoteEmbodiment 没有独立 get_observation；client 使用 reset/step 返回的观测。超时不会自动重放动作。reset 不代表机械臂归位或物体复位，任务准备回调负责该行为。
