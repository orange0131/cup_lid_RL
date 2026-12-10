# 测试与验收

依据 diff 选择测试，区分软件契约、原生仿真和真机结果。纯文档变更完成下列文档检查，不因此启动设备或运行完整测试套件。

## 文档变更检查

提交或审查前，按 diff 检查受影响的文档及引用：

1. 对照[文档归属与导航规则](README.md#导航层级)，确认新增或移动的正文有主要归属索引，并能沿索引从根 README 到达；普通正文的交叉引用不能代替索引入口。
2. 逐项审查新增链接的用途，确认没有重复导览、无理由的反向链接，或为减少链接而复制整份契约。必要的交叉引用直接指向相关章节。
3. 核对本地路径和章节锚点；文件或标题移动、重命名、删除时，用 `rg` 搜索旧路径、文件名或锚点，修正受影响的引用。
4. 对照实现核对描述，检查改动示例的语法、配置路径和命令入口；运行 `git diff --check`。

完成时报告检查范围及结果；无法验证的示例明确注明。导航可达性按索引关系检查，交叉引用是否有用由内容审查判断，不以链接数量或禁止所有交叉引用作为通过条件。

## 当前检查入口

命令来自 [pixi.toml](../pixi.toml)，从仓库根目录运行。`expo-ft` 激活时固定 ROS domain 为 43，其他 ROS 环境的测试继承调用方 domain；测试使用假设备不代表现场硬件通过。

| 入口 | 范围 |
| --- | --- |
| `pixi run --locked -e tooling quality-check` | 第一方 Python 的 Ruff 格式与保守 lint；不改写源码、不安装机器人／GPU 依赖，可作为 CI 检查入口 |
| `pixi run --locked -e tooling pre-commit validate-config` | 校验本地 hooks 配置 |
| `pixi run --locked -e tooling hooks-check` | 对所有 Git 跟踪的 Python 文件运行 hooks；格式 hook 可能改写文件，修正后再次运行应无变化 |
| `pixi run --locked robots-check` | 当前本体包测试，包括 mock、ROS 假设备、标定、时钟、下发与停止、规划、远程与管理；原生 MoveIt 检查有独立启用条件 |
| `pixi run --locked robots-image-check` | 无损／H.264 RGB 帧间传输、新 codec 注册扩展、资源界限、协商、54D／三相机独立进程、并发与失败停止；无硬件 |
| `pixi run --locked robots-remote-check` | Unix/WebSocket、会话、worker、对象 CLI、运行目录和三个 Franka 协议 |
| `pixi run --locked -e recording recording-check` | 无机器人依赖的 Run 生命周期、泛型数据读写、独立安装、快照、退出与失败处理 |
| `pixi run --locked -e recording workbench-check` | 本机历史、执行子进程、停止／失联／错误、HTTP 和目录约束；无需硬件 |
| `pixi run --locked -e policies openpi-check` | LIBERO 模型输入、动作块与推理失败回调 |
| `pixi run --locked -e policies pi05-car-check` | 54D 名称映射、模型契约和本地 websocket 往返／超时 |
| `pixi run --locked -e expo-ft expo-hardware-check` | 已构建工位的 ROS 包来源、Python 导入和机械臂／相机／CANFD 原生库加载；不打开设备 |
| `pixi run --locked -e expo-ft expo-ft-check` | 单左 FR3v2 模型、假 ROS 设备、只读模式、异步 RTC、模型握手、逐点／整段轨迹、GELLO／streaming 后端及交接、命令续期与失效、EXPO shadow／reward 契约、本地 RTC 信箱、执行及停止清理；不连接真机 |
| `pixi run --locked -e policies rgbdwam-check` | 执行步 RGB 历史、重复源帧、动作缓存、reset 和模型初始化失败清理 |
| `pixi run --locked -e policies lemon-cut-check` | MoveIt／PyRoki 两版的 mock Inspect 逐点执行、共享任务阶段、后端请求与按时间求值、输出帧变换、录制数据与任务约束、轨迹生成及感知适配；使用临时 CSV 和合成 URDF |
| `pixi run --locked lemon-experiment-check` | Lemon-cut 实验装配、完成／取消／失败清理，手部预设与增益服务；测试内假本体和隔离 ROS 参数节点，不连接设备 |
| `pixi run --locked sensor-recording-check` | 合成深度／触觉／六维力、本地与远程观测、可选 Inspect 适配与原生 RRD 往返；无需硬件 |
| `pixi run --locked robots-motion-check` | 轨迹插值、PyRoki 与 MoveIt 服务契约；无需硬件 |
| `pixi run --locked robots-moveit-check` | 独立原生 MoveIt FK／IK、OMPL、Pilz LIN 与双臂联合规划，开启 `LIA_MOVEIT_NATIVE=1`；不连接设备 |
| `pixi run --locked hand-drivers-check` | Sharpa／Wuji 驱动与 bringup 源码检查 |
| `pixi run --locked ros-sim-build`，随后 `ros-sim-controller-check` | 合成接口的 C++ 控制器检查 |
| `pixi run --locked sim-validate --robot-config <实例 YAML>` | 对已启动 Isaac 的三个 Franka 装配检查设备、相机与回合；属于会发送动作的原生检查 |
| `pixi run --locked sim-g20-hands-validate --robot-config data/robots/franka_lsharpa_rg20.isaac.yaml --output <新目录>` | 当前 G20／Sharpa 手部专项，使用独立原生关节反馈 |

RGBDWAM 实验装配另用 `pixi run --locked python -m pytest lia-workbench/tests/test_rgbdwam_experiment.py -q`，覆盖 `get_observation()`、二值手映射、深度转换、取消及清理，使用测试内假本体，不连接设备。

在相应 Pixi 环境使用 `python -m pytest <受影响测试文件> -q` 进一步缩小范围。`policies` 环境不安装机器人、Workbench、ROS 或 GPU 模型依赖；测试也不导入这些实现。
测试文件与任务存在只是入口证据，不是当前环境已经通过的声明。验证结果保存在 PR、CI 报告或运行产物中，并注明版本与执行范围。

Python 工具的范围、排除规则和暂存区使用方法见[开发指南](development.md#python-格式与提交检查)。仓库目前没有第一方 CI 配置；CI 可在安装 Pixi 后执行上表的 `quality-check`。纯格式迁移应核对改动仅来自 `ruff format`，比较迁移前后的 Python AST，并针对受影响的源码检查／契约选择测试；不为格式调整启动 ROS、仿真或真机套件。

## 工作台浏览器检查

先按 [Workbench quickstart](quickstart/workbench.md) 启动 8088 端口的 `mock_hold` 工作台。系统需要已有 Chrome／Chromium；另一个终端从仓库根目录运行：

```bash
pixi run --locked python lia-hub/web/tests/browser_smoke.py \
  --url http://127.0.0.1:8088 --output .lia/workbench-browser-evidence
```

检查使用独立临时浏览器配置，覆盖 JSON 错误提示、Bits UI 键盘操作、Setup、Run、Stop、实时预览与刷新、历史事件定位、独立 Rerun 页及移动布局。完成后检查输出报告，再按 quickstart 关闭工作台；此项只覆盖合成数据。

服务根目录内已有原生 RRD 与摘要的 Run 时，添加 `--review-run <Run ID>` 检查复核摘要、事件筛选和 Rerun 时间定位。画面与曲线仍须检查实际截图；recording ID 出现本身不证明数据已经加载。
检查真实实验时，运行中使用 `--observe-only` 验证实时画面与刷新重连；结束后使用 `--history-only --review-run <Run ID>` 验证历史与停止事件定位。这两种模式不执行 Setup、Run 或 Stop。
需要通过页面操作已准备的仿真实验时，传入 `--config-file <JSON 文件>` 使用该实验的配置；
省略时检查会提交 `mock_hold` 参数，只应用于无硬件示例。
使用 `--navigation-only` 单独检查查看器加载期间快速切页、缺失 Run 的 API 错误与恢复；该模式不操作实验，也可用于空历史服务。
浏览器检查将截图、浏览器日志与交互／导航模式的 `report.json` 写入指定目录。

## 独立机器人 MCP 检查

从根 Pixi `mcp` 环境按 diff 选文件，不把实验 `workbench-check` 当作 MCP 验收：

| 受影响契约 | 检查入口 |
| --- | --- |
| 配置与持久请求接纳 | `pixi run --locked -e mcp python -m pytest lia-workbench/tests/test_agent_config.py lia-workbench/tests/test_admission.py -q` |
| 应用会话、租期、控制进程与停止 | `pixi run --locked -e mcp python -m pytest lia-workbench/tests/test_application.py lia-workbench/tests/test_control.py -q` |
| 单位、模型、有限运动和采样反馈 | `pixi run --locked -e mcp python -m pytest lia-workbench/tests/test_robot_adapter.py -q` |
| 官方 MCP client、认证与组合归属 | `pixi run --locked -e mcp python -m pytest lia-workbench/tests/test_mcp.py lia-workbench/tests/test_environment.py -q` |
| 通用事件、关联、历史与记录 | `pixi run --locked -e mcp python -m pytest lia-workbench/tests/test_monitoring.py lia-workbench/tests/test_agent_recording.py -q` |

独立客户端的手动流程见 [机器人 MCP quickstart](quickstart/robot-mcp/README.md)。核对 open 不 reset、prepare 副作用、
请求 key 重试／冲突／重启未知、同机器人独占、不同机器人隔离、单调租期与操作期限、反馈时效和停止未确认。
ROS 本体变更另选 `lia-robots/tests/test_dual_franka.py` 中相关用例，验证命令保持超时、锁存 fault 与显式 stop 清除；
不能用会话 lease 检查代替设备 watchdog，也不能用进程回收代替停止证据。

监控验证包含 schema 1、64 条／256 KiB 上限、来源 scope 及同主体可见性、重复／冲突、按字段来源序号更新、
显式 call 关联、断流／epoch／gap、完整 RRD 历史与 `persisted:false` 接纳回执的区别。
浏览器检查 `#agents`、缓存观测、独立 `#agent-recording`、刷新重连与慢客户端；不调用实验 Setup／Run 代替验收。
前端构建使用 `pixi run --locked -e recording workbench-web-build`。

Agnes adapter 使用固定 revision `98bc11572ba162bcdf6ce2b29612a44508faf951`；SDK 导入、合成 transport、
合成第二来源和标准 Python MCP client 都只证明对应软件契约。真实 Agnes 另需实际 endpoint、用户选定 session、认证与
provider／model，验证自主工具调用、真实多模态图像消费、公开进度及关联；没有这些条件时明确记录未执行。
真实 Isaac／设备另外核验启动依赖、单位与 frame、来源时钟、标定、运动和停止，不把 mock 结果外推为现场通过。

## 尚不可用的入口

以下条目仍在清单或源码中，但依赖旧接口。恢复实现和相应验收之前，不作为可执行指南：

| 入口 | 缺口 |
| --- | --- |
| `robots-jtc-check` | 引用的 `lia-robots/tests/test_native_jtc.py` 已不存在 |
| `sim-robots-validate`、`sim-ur-validate` | 依赖已删除的 Robot、CommandHandle、模型／规划接口 |
| UR Sim／Inspect 插件 | UR Sim 插件依赖缺失的本体工厂与模型 API；UR Inspect entry point 也指向缺失模块 |
| `sim-check` | 含尚未迁移的 `test_validate_robots.py`、`test_validate_ur.py`；应选择本次改动涉及且已迁移的模块 |
| 完整 Policy 现场实验 | 核心契约检查已有独立入口；模型、相机／时钟、任务规划与设备侧能力须由实验调用方接入并验收 |
| `ros-check` 中的场景标定相关用例 | ROS 标定兼容模块仍转发到已删除的 `lia_robots.calibration`／`transport` |
| 旧 `workbench-*`、`robodojo-*` 及原 `isaac-vla` 流程 | 旧环境／任务已移除，旧 Workbench 记录和传输接口未恢复；不包括上表新增的 `workbench-check` |
| `lia-robots-calibration-tf` | console script 指向缺失的 `lia_robots.transport.calibration_ros` |

这些缺口应按新契约迁移，不能引用历史绿色结果证明当前可用。

## 验收边界

- 本体：检查动作维度、关节顺序和单位；下发不等待到位；异常锁存、停止确认、控制独占、失联清理和来源时钟。
- 计算：检查模型 digest、完整 URDF 起始状态、FK／IK 残差和轨迹速度／加速度；PyRoki 不检查碰撞，MoveIt 使用服务端场景，原生检查使用隔离模型。
- 原生仿真：独立测量关节、图像、时钟、reset 和停止。仿真器就绪与进程退出不代表动作或任务成功。
- 真机：另验设备身份、标定、状态时效、实际运动和停止；不沿用未标定几何的精度结论。
- Workbench：检查记录 Run 生命周期、无框架依赖、数组精度与时间、文件完整性和错误可见性；benchmark 调度与任务评分须迁移后另验。Hub、数据集出口和多人流程目前没有可验收实现。

报告分别写明执行结果、停止状态、证据完整性与任务成功；跳过、不可运行和历史结果均不计为当前通过。

`lia-workbench/tests/test_expo_rtc_rollout.py` 的跨仓库用例需要相邻 `../expo-ft` checkout；缺少时仅该集成用例跳过。其余信箱、回合隔离与停止测试独立运行。
