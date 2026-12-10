# 开发指南

当前开发入口是 `lia-robots`、`lia-sim`、Workbench 执行与记录、`lia-hub/web` 前台和 ROS 包。Hub 集中服务为骨架；benchmark 与部分 Policy 仍需迁移。

## 环境

依赖统一由根目录 [pixi.toml](../pixi.toml) 与 `pixi.lock` 管理。新增依赖时更新包元数据、Pixi feature 和锁文件；不另外创建 venv，也不通过 pip／uv pip 改写 Pixi 环境。

| 环境 | 用途 |
| --- | --- |
| `default` | Python 3.12、ROS 2 Humble、Inspect、robotd、PyRoki／MoveIt、SAM3 与构建工具 |
| `expo-ft` | 单左 FR3v2 cap v2.1 客户端、Inspect／Workbench；双 FR3v2、O30i、Orbbec 驱动与构建工具，模型服务独立运行 |
| `isaac61` | 独立 Isaac Sim 6.1 物理与渲染环境 |
| `recording` | 独立记录 SDK、本机工作台与测试；不安装 lia-robots、Inspect 或 ROS |
| `policies` | 统一的 `lia-policies` 包及轻量测试；不安装机器人、Workbench、ROS 或 GPU 模型依赖 |
| `tooling` | Python 3.12、Ruff 与 pre-commit；独立 CPU Linux 环境，不安装项目包、ROS、Node.js 或 GPU 依赖 |

```bash
pixi install --locked
pixi install --locked -e isaac61
pixi install --locked -e recording
pixi run --locked robotd --help
```

旧 `workbench`、`robodojo`、`isaac-vla` 环境不再定义。若锁文件与清单不一致，先在依赖变更中修复锁文件；不要用旧环境名或临时安装绕过。当前清单仍有部分指向旧代码的任务，运行前须核对所选入口。

`lia-robots`、`lia-sim` 和 `lia-workbench` 以 editable 包安装。ROS overlay 由 `ros2/activate.bash` 加载；按需运行 `ros-build`，Orbbec 使用 `camera-build`，手部驱动使用 `hand-drivers-build`。`expo-ft` 使用 `pixi run --locked -e expo-ft expo-ros-build`，产物独立放入 `ros2/build/expo-ft` 与 `ros2/install/expo-ft`，不复用 default 的 overlay；使用 `expo-hardware-check` 检查安装。构建不代表真机或任务验收通过。

`expo-ft` 的 Pixi 激活配置固定 `ROS_DOMAIN_ID=43`，进入该环境时自动设置；其他 ROS 环境继承调用方 `ROS_DOMAIN_ID`。应用代码不修改 domain。模拟器和客户端须使用同一 domain 与可互通网络。`.envrc` 为开发环境设置 `LIA_HOME=.lia`；未加载它时，本体默认使用 `~/.lia`。所有可能连接同一设备的进程必须共用 `LIA_HOME`，详见[运行目录](../lia-robots/docs/robotd.md)。

## Python 格式与提交检查

Ruff 是唯一的 Python 格式化工具；[根配置](../ruff.toml)同时约束本地命令、编辑器和 [pre-commit hooks](../.pre-commit-config.yaml)。工具版本在 Pixi 清单和锁文件中固定。只需要代码检查时，运行 `pixi install --locked -e tooling`，无需安装机器人环境。

```bash
pixi run --locked -e tooling format
pixi run --locked -e tooling quality-check
pixi run --locked -e tooling pre-commit run
pixi run --locked -e tooling hooks-check
```

`format` 会改写文件；`quality-check` 只检查格式和 lint，不改写源码，适合 CI。`pre-commit run` 检查暂存的 Python 文件，`hooks-check` 检查所有 Git 跟踪的 Python 文件；格式 hook 改写后须检查 diff、重新暂存并再次运行。hooks 使用 `language: system` 调用 `pixi run --locked -e tooling`，不另外安装 Ruff 环境；调用方须能从 PATH 找到 Pixi。

覆盖仓库内的 `.py`、`.pyi`，包括包源码、测试、脚本和第一方 ROS 包；不包含 notebook。目录发现遵守 Git ignore，并排除 `third_party/`、任意层级的 `vendor/`、`vendored/`、生成目录和 protobuf 输出、构建／安装／日志、虚拟环境、数据／模型／运行产物。完整排除表由根配置维护；`force-exclude` 让显式传入的 hook 文件名也遵守 Ruff 排除规则。修改规则时同时检查目录发现和显式文件输入。默认目标为 Python 3.12，benchmark 按包声明使用 Python 3.10。

初期 lint 仅启用 `E9`、`F63`、`F7`、`F82`，捕获语法、无效比较／控制流和未定义名称等错误；不启用未使用导入／变量、导入排序或现代化规则，也不执行 lint 自动修复。后续扩大规则范围应另开变更，不与格式化混合。

在独立 clone 中，可用 `pixi run --locked -e tooling pre-commit install` 安装 Git 提交 hook。Git worktree 通常共享 hooks 目录和仓库配置；在确认影响范围之前，使用上面的手动检查命令，不直接安装 hook 或修改共享的 `core.hooksPath`。本集成不会自动安装 hook。

[`.git-blame-ignore-revs`](../.git-blame-ignore-revs) 记录 Ruff 工具接入与机械格式化的迁移提交，该提交未改变业务逻辑。无需修改 Git 配置即可使用该列表：

```bash
git blame --ignore-revs-file .git-blame-ignore-revs -- path/to/file.py
```

忽略作用于整个提交，包括其中的工具配置变更。后续机械格式化提交可以加入列表；包含业务逻辑变化的提交应单独保留。rebase 改变 SHA 后须更新记录。

## 修改落点

| 内容 | 源码归属 |
| --- | --- |
| 本体契约、时钟、安装标定、锁 | `lia-robots/src/lia_robots/core/` |
| 设备名字、线路协议、单位和状态转换 | `lia-robots/src/lia_robots/robots/devices.py` |
| ROS 部件与固定装配 | `robots/parts.py`、`ros_embodiment.py`、`dual_franka.py` 和各具体本体模块 |
| 传感器适配、深度／触觉／六维力 | `lia-robots/src/lia_robots/robots/sensors.py` |
| 通用记录 Run 与格式 | `lia-workbench/lia_workbench/run.py`、`record/` |
| 实验执行、历史与本机服务 | `lia-workbench/lia_workbench/execution.py`、`history.py`、`server/` |
| 包内实验 | `lia-workbench/lia_workbench/experiments/` |
| 前台源码与浏览器验收 | `lia-hub/web/`、`lia-hub/web/tests/browser_smoke.py` |
| 可选 Inspect 观测转换 | `lia-workbench/lia_workbench/integrations/inspect.py` |
| FK／IK、PyRoki 点到点与 MoveIt 规划 | `lia-robots/src/lia_robots/planning/` |
| 远程代理／协议／托管 | `robots/remote/`、`rpc/`、`daemon/` |
| 世界、模拟设备、传感器与回合重置 | `lia-sim/src/lia_sim/` |
| 模型适配、任务阶段和成功条件 | `lia-policies/`、`lia-benchmarks/` |
| 设备驱动、控制器与 ROS 感知 | `ros2/src/` |

公共组件只消费明确契约和注入的依赖。具体本体选择设备组合；新增设备不在其他设备实现内增加分支。计算不读取现场设备、不下发动作。

## 配置与扩展

三个 Franka 工厂各自提供 `config(config_file, **overrides)`；OmegaConf 按 `DualFrankaConfig`、具体本体手部默认值、实例 YAML、调用覆盖的顺序组合。模型和手型由工厂固定，配置提供 `robot_type`、`robot_id`、设备身份、ROS 端点、相机尺寸、时钟和允许的安装标定。当前没有旧 `load_robot_config()` 或每本体 `defaults.yaml` 注册体系。

实例在 [`data/robots/`](../data/robots/)；所有当前支持的本体统一列在 [`data/robotd.yaml`](../data/robotd.yaml)，通过 `--robots` 选择实例。mock 用 `MockEmbodiment` 构造参数或清单中的 `robot_type: lia_mock`，不使用单独的实例文件。robotd 配置先在客户端解析为值，worker 再构造本体；`calibration_file` 等资源仍须在 worker 所在机器存在。托管类型由 `daemon/config.py` 的允许集合约束，不声称已提供任意第三方 robotd 插件发现。

Inspect 插件由包元数据注册；Sim 后端使用 `lia_sim.robot_backends`。新增插件需验证工厂、导入路径、配置和调用方都能使用，不能仅以 entry point 存在判断完成。

## 文档与验证

按 diff 选择受影响的用例和接口检查，相关检查通过后停止，不例行重复全套测试。文档变更核对源码、路径、链接、示例语法及 `git diff --check`。
