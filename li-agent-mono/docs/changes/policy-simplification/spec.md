# Policy 包精简

目标：接入模型时只维护输入输出适配和必要的推理入口；实验、设备与模型实现独立变化。参考本地 RoboLab 的轻量客户端和 EVA-CLIENT 的后端适配、调度分离，复用 Inspect 的 Policy／Controller。

整个 `lia-policies/` 只发布一个 `lia-policies` 包，使用一份 `pyproject.toml`。实现位于 `lia_policies/{openpi,pi05_car,rgbdwam,lemon_cut}/`，各目录不再单独打包；测试集中在 `tests/<policy>/`。统一从 `lia_policies.<policy>` 导入，仓库调用方随之迁移。轻量通信与 GPU runtime 按需安装，子目录不复制打包配置或上游源码。

## 职责与接口

- 学习型 Policy 对外实现 Inspect `info`、`config`、`reset(scene)`、`act(observation)`，返回 `ActionChunk`。普通动作块的消费由 Inspect Controller 负责。
- `client.py` 保存具体模型适配；`__init__.py` 只导出公共入口。已有通信库可直接使用，不新增注册框架、公共 Policy 基类或通用服务。
- `server.py` 仅在现有定制模型启动逻辑确有用途时保留，依赖在调用入口内加载。模型源码、权重和推理环境仍由外部系统负责。
- `protocol.py` 只保存实际共享的契约或映射。Pi05-car 保留独立契约文件；OpenPI 不凭空增加协议。
- 实验创建本体、Policy、记录器并管理资源。删除已失效的 Pi05 evaluation/review 与旧设备集成测试。
- 测试不导入 `lia-robots`，也不使用 Workbench；使用测试内的小型 mock、Inspect 数据对象与本地 socket。独立 Pixi `policies` 环境只安装所需适配包与测试依赖。
- Lemon-cut 数据直接读取 YAML／CSV，移除迁移资产清单、哈希门禁、来源身份结果和重复配置预校验。加载时只检查 CSV 结构、有限数值和递增时间；动作与执行时序约束留在 Policy／规划器的使用边界。

## 各 Policy 行为

OpenPI 保留双 RGB、8D 实测状态、7D 动作、224×224 预处理、选取动作前缀与 inference 回调。模型准备工具不属于机器人控制。

Pi05-car 保留 54D 名称映射、50 步 horizon、模型频率、checkpoint/normalization 身份和 80 ms 来源时差约束。取消机器人名称和实例 ID 门禁，依据实际动作和观测契约判断兼容性；允许已声明关节的不同排列并按名称映射。保留显式可配置的状态字段，不以此次整理宣称完成真机接入。通信保留有界接收与显式关闭。

RGBD-WAM 保留进程内 runtime，暂不新增网络服务。每个执行步调用一次 `update()`，缓存动作期间也更新 RGB 历史；控制契约为 30 Hz，相机无需同频。历史按 `t-16,t-12,t-8,t-4,t` 取样，启动不足时重复首帧，允许不同执行步引用同一来源图像。Workbench 实验通过本体 `get_observation()` 取得当前输入。保留 `[32,16]` 输出、二值手通道、reset、失败清理和 inference 回调。

lemon-cut 实现同一个 Inspect Policy 接口：`LemonCutPolicy(info, *, data, perception, motion, hands, gains, ...)`。每次 `act(observation)` 返回一个绝对位置 Action，使用 `action_horizon=1`／`replan_interval=1`，Controller 经 `Embodiment.step()` 顺序下发。保留阶段、目标几何、规划约束、录制点与时间、手部定时保持和手臂实测到位检查；取消旧 Control、operation、wait 和整段轨迹提交接口。

规划器由调用方注入，返回有名称和原始时间的轨迹点；Policy 用规划后的新反馈核对实测起点与轨迹首点，再按来源时钟逐点消费，未到计划时刻保持上一目标，不跳点、不重采样。控制频率无法消费相邻样本或反馈超时时明确失败。录制回放迟到时从实际下发时刻顺延后续点，保留所有样本及点间隔，不加速追赶；记录原始与实际回放时间。手部预设到本体坐标的映射由调用方注入；模型特定目标与单位仍须匹配本体。

感知、规划、手部映射与增益通过小型显式端口注入。ROS 感知适配不持有 Run；设备增益由调用方提供，不能静默忽略。`result()` 区分序列结束和物理成功；失败抛出异常并保留结果，后续调用不继续。调用方负责停止本体后恢复增益和关闭资源。普通取消使用 Inspect 执行停止机制，也支持注入取消事件；感知或规划期间收到取消，返回后不得再输出动作。

本次逐点执行不依赖 trajectory-execution 草案，不提供设备自主整段提交的新能力。完整真实模型、ROS 感知和现场参数仍需外部环境验证。

## 验收

- 四个 Policy 的核心可在没有 `lia-robots`、Workbench、ROS 和模型框架的测试环境中导入和测试。
- 迁移前后的模型输入、动作值、来源时刻、阶段顺序与回调语义由契约测试覆盖。
- 非法模型输出、socket 超时、执行步索引不连续、部分模型启动失败、任务取消与阶段失败可见，不生成替代动作。
- 两份任务轨迹 CSV 随 Git 和 wheel 分发，单元测试使用临时 CSV 验证流程。现有轨迹值和任务参数不改，允许正常编辑配置与 CSV，不再要求维护历史哈希。真实数据加载与模型、设备验收另行报告。
- README、quickstart 和 Pixi 检查入口与实际实现一致，不保留失效启动命令。

实施顺序与检查命令见[实施计划](plan.md)。

## Lemon-cut 重写

沿用现有行为，按“小接口封装完整计算、数据和控制只在一处解释”的原则重新生成实现。配置、两份 CSV、27 个任务阶段、命名动作、来源时间、手部停留、末端到位、取消和增益恢复保持不变。保留 `LemonCutPolicy`、`PolicyData` 及调用方注入方法，不恢复已删除的资产校验或通用运行框架。

| 模块 | 接口与职责 |
| --- | --- |
| `data.py` | `PolicyData.load()`、具名轨迹值；YAML/CSV 读取与列映射 |
| `policy.py` | `reset/act/result/close`；顺序任务流程、实测反馈、逐点回放 |
| `planning.py` | `resolve_targets()` 和 `motion_request()`；目标几何与规划意图，普通数值输入输出 |
| `perception.py` | 可选 ROS `Perception.resolve/close`；来源时刻与 Action 生命周期 |
| `cut_trajectory.py` | `generate_cut_path(start_pose, cut_orientation, parameters)` 返回时间与位姿；`solve_path(chain, times, poses, seed)` 返回关节样本；局部运动学实现隐藏在同一模块 |
| `tool/generate_cartesian_cut_trajectory.py` | 解析现有 CLI 参数、读取模板、装配计算和输出 CSV |

删除 `protocol.py` 与 `targets.py`，不给旧模块保留转发层。各依赖的方法由 Policy 使用处和 README 说明，不为单一实现新增基类、注册表或求解器框架。Policy 内部使用顺序生成器表达阶段和等待，取代跨方法共享的活动类型、目标、计时器和点索引；每次 `act` 仍只产生一个 Inspect Action。

轨迹计算保留当前采样、五次平滑、锯切包络、逐点 IK 初值传递、限位和残差语义。显式输出时间，速度倍率只缩放时间。CSV 列名和固定右臂命名只存在于 CLI；核心按传入关节链计算，不依赖机器人包。与旧实现对比数值、阶段事件、动作节拍；测试使用局部假本体、假 ROS 通信和小型数值模型。
