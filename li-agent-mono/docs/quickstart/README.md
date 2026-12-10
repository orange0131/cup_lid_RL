# Quickstart

从场景选择 quickstart，按页面顺序复制命令。每篇说明环境、启动、预期结果和关闭方式；命令从仓库根目录运行。

<a id="robots"></a>

## 机器人 quickstart

| 要做什么 | 入口 | 前提 |
| --- | --- | --- |
| 在 Python 中调用 mock | [无硬件示例](robots.md#无硬件示例) | Pixi `default`，无设备 |
| 通过 robotd 调用 mock | [远程本体](robots.md#robotd-与远程本体) | 两个终端，无设备 |
| 降低远程 RGB 传输带宽 | [RPC 图像帧间传输](image-transport.md) | 双端相同源码 revision，提供无硬件基准 |
| 启动双 FR3v2 仿真并读取观测 | [Isaac](robots.md#isaac-双-fr3v2) | Isaac Sim 6.1 GPU 环境和可用显示器 |
| 独立计算运动轨迹 | [规划示例](robots.md#运动规划当前-embodiment-接口) | Pixi `default`，无设备 |
| 记录并读回 mock 观测 | [观测录制](robots.md#观测录制) | 已启动 robotd mock |

真机需先完成[工位准备](robots.md#真机准备)，目前没有通用的一键真机流程。

<a id="workbench"></a>

## Workbench quickstart

[机器人 MCP](robot-mcp/README.md)：将真机、Isaac 或 mock 接入标准 MCP，选择连接已有 robotd 或组合启动环境，再读取观测、执行运动并查看监控。包含通用客户端和可选 Agnes 接入步骤；真机沿用工位的驱动与标定配置。

[无硬件工作台](workbench.md)：启动前台、执行合成实验、查看历史与原生 RRD；也提供独立记录 SDK 和 robotd mock 的连接示例。前台使用仓库内 `lia-hub/web`，无硬件示例只需要 Pixi `recording` 环境。

<a id="rgbdwam"></a>

### RGBD-WAM / Franka-Wuji

[Workbench 实验](rgbdwam.md)：模型准备、Isaac 启动、头部 RGB-D 推理、三相机记录与视频，以及真机深度配置。

### pi0.5 / 单左 FR3v2

[单左臂部署](pi05-single-franka.md)：原 cap v2.1 七维模型及 Franka＋Sharpa 29 维模型，通过 expo-ft 环境完成只读观测、推理检查和有限步数控制。

## 尚未提供完整 quickstart 的场景

下列页面提供资产与工位准备信息；端到端运行仍需完成对应集成。

<a id="openpi"></a>

### OpenPI / LIBERO Panda

[部署准备](openpi-libero.md)：模型与场景来源、准备工具及运行条件。

<a id="pi05-car"></a>

### Pi05-car / Franka-Wuji

[部署准备](pi05-car.md)：模型服务边界与真机工位配置。

<a id="robodojo"></a>

### RoboDojo

[部署准备](robodojo.md)：runtime 锁文件、兼容补丁与运行条件。

<a id="lemon-cut"></a>

### Scripted lemon-cut / Franka-Sharpa-G20

[Workbench 实验](lemon-cut/scripted-policy.md)：资产检查、服务前提、Isaac 实验入口与真机准备。
