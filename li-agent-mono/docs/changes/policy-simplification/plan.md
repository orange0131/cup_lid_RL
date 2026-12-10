# Policy Simplification Implementation Plan

> 执行方式：在当前会话按 `superpowers:executing-plans` 逐项实施；依据用户“写计划和实行步骤，然后逐个实现”的授权连续执行。

**Goal:** 收拢模型适配，移除旧执行耦合，让四个 Policy可以用小型 mock 独立验证。

**Architecture:** 学习型客户端实现 Inspect Policy；定制服务入口与实际共享契约按需保留。scripted policy 保留任务算法，逐点动作由 Inspect Controller 经 Embodiment.step() 下发；感知、规划、手部映射与增益由调用方注入。

**Tech Stack:** Python 3.12、Inspect Robots、NumPy、OpenPI client、websockets、SciPy、PyYAML、pytest、Pixi。

**Spec:** [行为与边界](spec.md)。

## 全局约束

- 测试不导入 `lia-robots` 或 Workbench，不启动 ROS、GPU 模型或设备。
- 环境只使用根 `pixi.toml`、`pixi.lock`；执行检查使用 `pixi run --locked`。
- 不改模型维度、单位、时序、原始轨迹、标定和任务参数。
- 不新增公共注册机制、通用服务框架或机器人执行接口。
- 文件移动保留各 Policy 子模块的公共类导出，统一命名空间为 `lia_policies`；实际删除的旧入口在所属文档中说明。

## 审查重点

- 字段映射正确但动作顺序错误：Pi05 反序标签与往返映射测试。
- 推理失败或超时后产生替代动作：已有失败回调及真实 socket 测试。
- reset 后继续消费旧动作或历史：RGBD reset 与逐帧输入测试。
- 初始化中途失败泄漏模型：脱离 Workbench 的直接生命周期测试。
- scripted 失败继续后续阶段或改写录制：mock 阶段故障、取消、轨迹逐点一致性测试。

## 1. 独立测试环境

文件：根 `pixi.toml`、`pixi.lock`，统一包元数据按实际依赖调整。

- [x] 增加 `policies` 环境，安装统一适配包、pytest 和轻量通信依赖；不安装机器人、Workbench、ROS、Torch/JAX。
- [x] 配置 `openpi-check`、`pi05-car-check`、`rgbdwam-check`、`lemon-cut-check`，每条仅执行对应 Policy 测试。
- [x] 更新锁文件，确认环境中不包含 `lia-robots`、`lia-workbench`。

## 2. OpenPI

文件：`lia-policies/lia_policies/openpi/{__init__,client,server}.py`、README。

接口：保留 `LiberoConfig`、`LiberoPolicy(info, *, client, config=None, on_inference=None)`。

- [x] 先运行现有 `test_client_policy.py`，建立绿色基线。
- [x] 将适配实现放入 `client.py`，包入口仅导出公共类；现有 launcher 移到 `server.py`，提供 `python -m lia_policies.openpi.server`。
- [x] 保留 checkpoint 准备工具和服务验证；更新 quickstart 涉及的路径。
- [x] 运行 `pixi run --locked -e policies openpi-check`，检查服务 `--help` 不加载模型。

## 3. Pi05-car

文件：`lia-policies/lia_policies/pi05_car/{__init__,client,protocol,server}.py`、tests、README；删除旧 `evaluation.py`、`review.py`、`test_robot_control.py`、旧 launcher。

接口：保留 `Pi05CarPolicy`、`Pi05CarConfig`、映射函数和 `Pi05WebsocketClient`；配置取消 `robot_type`、`robot_id`。

- [x] 删除测试对旧机器人包的依赖，使用 Inspect 声明与测试内 mock 建立其余契约基线。
- [x] 添加不同本体身份、反序标签映射的验收测试；先确认旧实现拒绝它们。
- [x] 将模型布局、映射和配置集中到 `protocol.py`；Policy 与薄 websocket client 收入 `client.py`，通信依赖延迟导入。
- [x] 去除身份与固定排列门禁，保留关节集合、单位、动作语义、来源时间和 checkpoint 校验；精简重复元数据校验。
- [x] 移动服务入口，删除旧实验／复核代码，更新 README。
- [x] 运行 `pixi run --locked -e policies pi05-car-check`，覆盖实际本地 socket 往返、错误和超时。

## 4. RGBD-WAM

文件：`lia-policies/lia_policies/rgbdwam/{__init__,client,runtime}.py`、tests、README。

接口：保留 `RgbdWamPolicy`、`BundleRuntime.update/predict/reset/close`。当前历史按执行步更新，允许重复来源帧；Workbench 的本体观测接入位于 `experiments/rgbdwam/`。

- [x] 运行现有纯 Policy 测试；将旧 Workbench 生命周期测试改为直接构造、失败和关闭 runtime。
- [x] 将 Policy 收入 `client.py`，保持 runtime 独立和重依赖延迟导入；修正文案中的旧 daemon 假设。
- [x] 补充 reset 后旧动作不复用和 inference 失败的契约检查。
- [x] 运行 `pixi run --locked -e policies rgbdwam-check`，不加载真实权重。

## 5. Lemon-cut

文件：`lia-policies/lia_policies/lemon_cut/{__init__,protocol,data,policy,planning,targets,perception}.py`、tests；删除旧 runtime 装配与失效启动工具。

接口：`LemonCutPolicy(info, *, data, perception, motion, hands, gains, ...)` 实现 Inspect `reset/act`；`result()` 返回阶段结果。`RecordedTrajectory(joint_names, points)` 是数据值，不提供执行方法。

- [x] 将 CSV 样本与轨迹归入 `data.py`，解除旧机器人导入。
- [x] 编写测试内 mock Embodiment，经 `DefaultController.next_action()` 与 `step()` 验证阶段和逐点下发；测试 fixture 使用临时 CSV，不修改原始配置。
- [x] 用 Inspect 状态机替换旧 Control／operation／wait；每次仅输出一个 Action，按来源时钟保持或顺序消费下一点。
- [x] 保留手部最小停留、末端到位与速度检查、切割起始检查、增益阶段、取消与失败锁存；禁止丢点、无声明重采样和错误后继续。
- [x] 将目标几何和规划约束保持为纯计算；规划意图以普通值传给调用方求解器，不导入具体机器人。
- [x] 保留可选 ROS 感知，解除旧 Run/helper 耦合；删除旧规划器装配、增益检查和服务启动工具。
- [x] 覆盖录制点和时间、实际低频/迟到、保持非活动关节、到位超时、感知/规划/增益失败、取消、reset，以及数据拒绝路径。
- [x] 运行 `pixi run --locked -e policies lemon-cut-check`。

## 6. 文档与收尾

- [x] 更新 `lia-policies` 及子包 README、受影响 quickstart 和测试入口说明。
- [x] 搜索旧入口与测试中的机器人依赖；验证包级导入、服务帮助命令、修改文档的链接和示例。
- [x] 运行 `git diff --check`，逐项审查差异；相关测试通过后不重复跑全仓库套件。
- [x] 报告已实现的简化、各包检查结果，以及未验证的模型／设备链路。

## 7. 合并发行包

目标结构：`lia-policies/pyproject.toml`、`lia-policies/lia_policies/{openpi,pi05_car,rgbdwam,lemon_cut}/`、`lia-policies/tests/<policy>/`。沿用已通过的行为测试，不增加兼容转发包。

- [x] 合并元数据与依赖，迁移四个实现目录和测试；移除各 policy 的独立 `pyproject.toml` 与重复命名层。将 OpenPI 许可文件移到对应目录，删除空 `sources/`。
- [x] 更新导入、资产定位、工具路径、Pixi 安装与检查入口；更新仓库内调用方和文档。
- [x] 更新 Pixi 锁文件；运行四个受影响模块的测试，检查统一包导入、wheel 内容、内置配置与服务 `--help`。
- [x] 检查旧路径和发行包名残留、文档链接、示例与 `git diff --check`。

## 8. 精简 Lemon-cut 数据加载

- [x] 删除迁移资产清单与校验工具、配置中的来源哈希、`PolicyData.identity` 和结果中的资产身份。
- [x] 用普通 YAML 读取替代整套配置预校验；保留 CSV 结构、数值和时间检查，执行边界沿用 Policy 的约束。
- [x] CSV 路径按配置文件解析，保留 `data_dir` 覆盖；验证编辑 CSV 不需要清单，以及从其他工作目录加载。
- [x] 更新说明，运行 Lemon-cut 相关测试和实际录制文件加载检查。

## 9. Lemon-cut 整体重写

依据 spec 的“Lemon-cut 重写”，在当前工作区连续实施；先保存未提交旧实现作为临时对照，再删除并重建受影响文件，不修改配置和 CSV。

- [x] 保存当前 Policy 动作／阶段对照与生成器参考；运行现有 Lemon-cut 测试建立基线。
- [x] 重建 `cut_trajectory.py` 和薄 CLI，补充纯路径、时间倍率、链求解与 CSV 输出测试；与原生成器多刀／姿态变化的输出对比。
- [x] 重建 `policy.py`，以顺序流程和局部等待实现原 Inspect 契约；现有阶段、时序、取消、规划漂移与失败测试全部通过。
- [x] 保留已精简的数据读取接口，重建规划与感知实现，合并目标计算，删除无消费者的协议声明；补充感知公共接口与资源关闭检查。
- [x] 更新公共导出与说明，检查打包内容和依赖边界；限定本模块测试并做一次独立复核。
