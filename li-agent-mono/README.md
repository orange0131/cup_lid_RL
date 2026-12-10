# Li Agent

Li Agent 面向多本体机器人实验：在真机或仿真中采集数据，接入外部训练得到的 Policy，运行任务并复核结果。训练算法、算力、权重和模型推理服务由外部系统负责；本仓库负责机器人接入、仿真、策略适配和实验侧集成。

## 当前实现

当前可用主链路是调用程序 → `Embodiment` → ROS 设备。调用程序可以直接构造本体，也可以通过 robotd 连接独立 worker 中的本体。设备协议、单位转换和停止属于本体；任务阶段和成功判定属于 Task／Policy；运动学和规划使用本体模型独立计算。

| 项目 | 当前范围 |
| --- | --- |
| [lia-robots](lia-robots/README.md) | mock、三种双 FR3v2 装配；Inspect Embodiment、Unix/WebSocket 远程代理、多实例 robotd；安装标定及独立 PyRoki 计算与 MoveIt 规划 |
| [lia-sim](lia-sim/README.md) | Isaac 场景、物理时钟、传感器和三种双 FR3v2 模拟设备；UR 与部分旧验收工具尚未迁移 |
| [ROS 工作区](ros2/README.md) | 驱动、机器人描述、控制器、感知与场景配置；各包的依赖和接入状态见包说明 |
| [lia-policies](lia-policies/README.md) | OpenPI／Pi05-car 客户端、RGBD-WAM 本地模型适配与 lemon-cut Inspect 逐点策略；独立 mock 契约测试 |
| [lia-benchmarks](lia-benchmarks/README.md) | 保留 RoboDojo／LIBERO adapter；依赖已删除的 Workbench 记录和传输模块，当前无法按旧流程运行 |
| [lia-workbench](lia-workbench/README.md) | 通用记录 SDK、独立实验执行、持久历史与 HTTP API；旧 Journal、遥操、批量测评与上传尚未接入 |
| [lia-hub](lia-hub/README.md) | web 提供本机操作台与历史界面；hub 集中产物服务仍为目录骨架 |

UR 插件的元数据和源码残留不代表当前已支持。

## 开始使用

环境由 [pixi.toml](pixi.toml) 与 `pixi.lock` 管理：`default` 用于机器人集成，`isaac61` 用于仿真，`recording` 用于独立记录 SDK 和本机工作台。从仓库根目录安装：

```bash
pixi install --locked
pixi run --locked robotd --help
```

启动示例、开发环境、验证方法和架构说明统一从[文档导航](docs/README.md)进入。

## 目标工作流

机器人示教／运行 → 数据采集与检查 → 数据集导出 → 外部训练 → Policy 接入 → 任务测评与复核。本机实验操作和记录历史已提供；多人项目管理、上传、集中查询与数据集出口属于后续范围。

Workbench 在独立执行进程中组合本体、Policy 和任务，通过现有契约取得和释放本体控制权；它管理实验进程，robotd 管理本体进程。通用记录 Run 仍可被外部脚本独立使用。
