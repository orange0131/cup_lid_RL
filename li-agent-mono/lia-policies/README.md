# lia-policies

Policy 包提供 Inspect Policy：输入观测，输出 `ActionChunk`，不创建机器人或 Workbench Run。实验调用方组合 Policy、Controller、本体与记录器，并负责资源释放。

整个目录只发布一个 `lia-policies` 包，安装配置集中在根 `pyproject.toml`。每个 Policy 在 `lia_policies/` 下占一个目录，通过 `lia_policies.<policy>` 导入；测试集中在 `tests/` 下的对应目录。

学习型适配位于各 Policy 的 `client.py`；需要定制模型加载时提供 `server.py`，模型源码和权重仍来自外部系统。RGBD-WAM 保留进程内 runtime。只有实际共享的模型契约才单独放入 `protocol.py`，不要求统一通信协议或注册框架。

| Policy | 职责 | 当前接入状态 |
| --- | --- | --- |
| [openpi](lia_policies/openpi/README.md) | LIBERO 双 RGB／末端状态到 action chunk 的适配与模型准备工具 | 核心 Policy 独立；LIBERO rollout 依赖缺失的 Workbench |
| [pi05_car](lia_policies/pi05_car/README.md) | 54D 名称映射、模型契约、websocket client 与服务入口 | 可独立组合；设备字段、单位和相机角色仍需对齐 |
| [pi05_single_franka](lia_policies/pi05_single_franka/README.md) | 7D 单左 FR3v2／29D 左臂＋Sharpa、双 RGB、checkpoint 服务契约与异步 RTC | 由 Workbench expo-ft 实验组合；现场运动与任务结果另验 |
| [rgbdwam](lia_policies/rgbdwam/README.md) | 头部 RGB-D／16D 模型与执行步 RGB 历史 | Workbench `rgbdwam` 实验已接入二值手代理与本体观测；现场深度配置及任务效果另验 |
| [lemon_cut](lia_policies/lemon_cut/README.md) | MoveIt／PyRoki 两个策略，共用任务阶段与录制动作回放 | 注入对应规划器、感知、手部映射和增益；经本体 `step()` 执行 |

```python
from lia_policies.openpi import LiberoPolicy
from lia_policies.pi05_car import Pi05CarPolicy
from lia_policies.rgbdwam import RgbdWamPolicy
from lia_policies.lemon_cut import MoveItLemonCutPolicy, PyrokiLemonCutPolicy
```

`transport` extra 提供 OpenPI／Pi05 websocket 依赖；`rgbdwam` extra 提供本地 bundle 的 GPU runtime 依赖。普通导入不加载模型框架。

普通动作块由 Inspect Controller 消费。RGBD-WAM 在每个执行步更新模型历史并消费缓存动作，lemon-cut 按逐步反馈决策，均每次返回单个动作。任务阶段完成与真实任务成功分别报告。

测试使用独立 Pixi `policies` 环境，只依赖测试内 mock 和本地通信；不导入机器人、Workbench、ROS 或 GPU 模型。完整模型与现场接入仍须核对关节名、单位、采样时间、控制频率和错误语义。
