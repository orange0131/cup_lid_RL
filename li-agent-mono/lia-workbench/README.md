# lia-workbench

独立机器人 MCP、本机实验执行服务与通用记录 SDK。`workbench mcp --config <JSON>` 连接已有 robotd，
`workbench up --config <JSON>` 显式创建并拥有本次 robotd 及其选定实例；二者均不自动 reset 或取得控制权。
MCP 不加载实验、`Execution` 或 Task／Policy；同包、同记录根目录与通用 record 层复用不代表共用实验执行管理。
实验服务通过 HTTP API 支持操作台、实时预览、运行历史和单次详情；
外部程序也可直接 `import lia_workbench`，提交字典、指标和 NumPy 数组，保存为可独立读取和展示的原生 Rerun RRD。
记录使用 Rerun SDK，跨进程快照使用 NumPy 和 MessagePack；不提供开发期旧 RRD 或 Lia MCAP 导入。独立记录 SDK 无需 lia-robots、Inspect、ROS、MCP 或 Agnes。
Run 管理一次记录的目录、配置、步数和关闭；任务循环、设备控制与成功判定由调用方负责。

## 独立机器人 MCP

机器人 agent 接入集中在 `lia_workbench/agent/`，独立于实验执行与通用记录 SDK：

| 位置 | 职责 |
| --- | --- |
| [`agent/mcp/`](lia_workbench/agent/mcp/) | 工具 schema 与官方 MCP SDK 的 Streamable HTTP `/mcp` 适配 |
| [`agent/monitor/`](lia_workbench/agent/monitor/) | 通用外部事件、前端投影、HTTP／SSE 与记录历史查询 |
| [`agent/config.py`](lia_workbench/agent/config.py) | `AgentConfig` JSON 配置 |
| `agent/application.py`、`contracts.py`、`admission.py` | 与传输无关的控制会话、操作规则、依赖契约与持久请求接纳 |
| `agent/control.py`、`robots.py` | 独立控制进程与 robotd／本体／PyRoki 适配 |
| `agent/recording.py`、`redaction.py` | agent 事件记录适配与脱敏；复用通用 `Run`、`record/` |
| `agent/composition.py`、`environment.py` | 依赖装配、显式组合启动与资源归属 |

工具 schema 定义于 [`agent/mcp/tools.py`](lia_workbench/agent/mcp/tools.py)。应用规则通过显式契约调用适配器，
不依赖 MCP SDK 或 Agnes。根目录的 `server/` 只承载实验工作台 HTTP 服务，`Run`、`record/` 不依赖 `agent/`。
记录上下文由服务自动创建，不需要外部 agent 启动实验或注册 Policy。

| 配置 | 契约 |
| --- | --- |
| `root`、`endpoint`、`robots` | 必填记录根目录、robotd Unix／WebSocket 地址、允许实例名到 `RobotConfig` 的映射 |
| `robotd_config` | `up` 必填的 robotd 配置；`mcp` 不据此启动实例 |
| `host`、`port`、`public_url` | 默认 `127.0.0.1:8090`；发布地址是 origin，不含路径或凭据 |
| `token_files`、`source_scopes` | principal 到 Bearer 文件、允许外部事件来源 scope 的映射 |
| `robotd_token_file` | 可选内部 robotd 凭据，与 MCP 身份分开 |
| `lease_s`、`rpc_timeout_s` | 默认 90、5 秒；lease 必须大于 RPC 超时 |
| `startup_timeout_s`、`shutdown_timeout_s` | 默认 120、15 秒；有界启动和清理 |
| `web_dir` | 可选已构建前端目录；默认根页面转到 `#agents` |
| `max_image_bytes`、`max_image_edge` | 默认 2 MiB、1024 像素，限制工具返回的 PNG 图像 |

文件路径相对于 JSON 配置目录解析，`endpoint` 则是完整 URI。每个机器人可设 `backend`（`pyroki` 或 `null`）、
命名 `groups`、`prepare_effects`、`velocity=0.3`、`acceleration=0.6`、`tolerance=0.02`、
`feedback_age_s=0.5`、`stop_timeout_s=3`、`operation_timeout_s=30`、`plan_valid_s=30`。
`stop_timeout_s` 是等待停止采样证据的独立 wall-time 上限；它与源时钟状态新鲜度及会话租期分别计时。
速度、加速度与容差使用该关节的设备单位及秒；混合 rad／count 的装配必须按描述核对数值意义。
`joint_tolerances` 可按完整关节名覆盖默认容差，用于起点、到位与停止采样判定；未列出的关节保留 `tolerance`。
整数计数设备应根据已验证的量化分辨率显式设置 count 容差，不沿用手臂的 rad 数值；反馈与停止证据保留逐关节误差和实际阈值。
`robot_describe` 返回完整关节名、组、限位、状态单位、相机、模型身份、链 base／tip、准备副作用及计算范围。
自定义组不自动成为可求解 FK／IK 的模型链。

控制流程是 `control_open` → `control_prepare` → 观察／有限 operation → `robot_stop`／`control_close`：

- open 仅分配应用会话；prepare 显式 reset 并取得控制权，可能连接设备、保持位置或重置配置场景。
  同一机器人只允许一个控制者，同一会话只接纳一个活动操作；不同机器人独立。
- prepare、`robot_move_joints`、`robot_execute_plan` 要求 `request_key`，返回 `operation_id` 后查询 `operation_status`。
  同一 principal／会话内 key 唯一，工具及参数相同返回原操作，换工具或参数则冲突；接纳持久化先于设备副作用。
  重启将未确认操作标为 unknown，不恢复控制、不重放旧 key，不承诺设备故障下 exactly-once。
- 会话 lease 使用服务端 monotonic 时钟。成功的准备、运动提交、观察／计算、stop 和 `control_renew` 可续期；
  `control_status`、`operation_status`、列表、监控及后台操作进展不续期。到期关闭并尝试停止／释放，过期会话不能复活。
  HTTP 断开或请求超时不等于取消，需按操作 ID 查询或显式取消。
- 运动要求完整命名所选组关节，未选关节保持测量起点；服务按本体时钟逐点下发，并检查新鲜反馈、容差与期限。
  设备声明的 `hold_tolerances` 仅用于测量起点归一化；计划同时返回 `measured_start`、命令 `start` 与 `start_adjustments`，不放宽请求目标限位。
  `submitted`、`sequence_complete`、`feedback_reached`、`stop_confirmed` 与 `task_success` 分开表达；
  step 返回、计划成功、耗尽时长或进程退出都不能作为动作成功。无充分反馈时保留失败／unknown。
  取消、超时及故障走独立停止路径；停止未确认时拒绝下一运动，先核实设备与清理结果。
  有限运动测量到位后显式请求 stop／hold 并采样确认，保留 `stop_evidence`，再报告成功终态。
- FK／IK 使用所选 URDF 链 base 到 tip 的 4×4 刚体变换，平移单位米；输入／返回的命名关节目标使用设备单位，
  URDF 坐标转换留在适配器。PyRoki **不做碰撞检查**，规划结果明确 `collision_checked: false`。
  计划绑定会话、模型／映射身份、起点和有效期；显式执行前复核实际起点，失配拒绝，不自动重规划。
- `robot_observe` 在准备后读取最近样本并返回有界 MCP 图像内容；保留来源时间、时钟和样本元数据，
  不宣称同步采样。机器人停止确认仍受本体契约与采样证据限制，不证明连续物理静止或任务成功。

连接模式退出只清理自己的会话，已有 daemon、实例及外部驱动保留。组合模式通过 robotd 既有监督机制管理本次资源，
拒绝接管已占用 endpoint；启动失败逆序回滚，退出先清理控制再关闭拥有的 daemon 与依赖。
worker 已构造、MCP 可连接、反馈可用、控制已准备和设备已停止分别报告。

## Agent 监控与通用事件

独立 `/api/monitor/snapshot`、`events`、`stream`（SSE）和 `history` 提供快照、游标增量及历史。
浏览器 `#agents` 展示 Lia 工具、会话、反馈和停止；独立 `#agent-recording` 使用监控的受控 RRD 产物入口。
页面 observation／image 接口只读已缓存的观测，不驱动本体采样；没有缓存或缓存陈旧不意味着机器人当前状态。
浏览器关闭、刷新、慢消费与外部观察适配器退出均不续租、不取消控制。未接外部来源时明确显示进度未接入。

外部适配器向 `POST /api/monitor/events` 发送 `{"events": [...]}`，单批 1–64 条、HTTP 请求体最多 256 KiB，
单事件最多 64 KiB。信封使用 `schema_version: 1`，包含 `source`、`source_instance_id`、`source_session_id`、
`source_event_id`、`type`、`timestamp`（ISO 时间或 null）、`correlation`、`data`；
可选非负整数 `source_sequence` 和按来源命名的 `extensions`。其他版本拒绝；未知类型保留为来源事件，不更新任务状态。

认证 principal 必须拥有匹配 `source_scopes` 的来源／实例／会话；来源会话第一次归属后不能被另一主体接管，
外部来源不能使用 `source: lia`。四字段来源身份相同、内容相同视作重复，内容不同返回 409。
`task.status`、`task.progress`、`task.result` 分别维护自己的来源序号，迟到 progress 不因较新的 status 被抹掉；
缺少序号时标记顺序未知。来源时间不构成跨系统全局顺序。

接纳会提交独立 record 上下文，回执的 `accepted`／`duplicates` 是事件身份列表，`persisted: false` 表示尚未确认落盘；
内存游标和适配器 checkpoint 都不是持久化水位。记录关闭后完整 RRD 才能作为历史证据。
增量窗口有界，必须检查 `epoch`、`gap`、`earliest_cursor` 和丢弃计数；重启恢复及历史分页只读已完成 `records.rrd`，
不恢复 partial、未落盘事件或来源保留窗口外的数据。历史按文件与生产者 sequence 排列，不伪造全局执行顺序。

工具链只通过显式 Lia `call_id` 关联，附带控制 `session_id`、`operation_id`、`recording_id`；
外部 `tool_call_id` 保留自己的来源身份。迟到结果可补充关联，不按名称或时间猜测，两方事件不重复算成两次机器人动作。
快照、SSE、历史、缓存观测与 RRD 产物仅对同一认证主体可见；完成文件发布与设备／任务成功分开报告。
Agnes 是首个可选只读来源，SDK 依赖、映射与版本见 [Agnes 观察适配](integrations/agnes/README.md)。

默认仅本机 loopback，所有入口校验 Host／Origin。非 loopback 必须配置 HTTPS `public_url` 和身份文件，
并部署受信任的 TLS 认证代理；后端本身不提供 TLS。Bearer 文件设为 `0600`，token 至少 24 字符。
代理验证每个用户后向后端注入该用户专属 principal token，并阻止客户端伪造或绕过；后端仅对代理开放。
不要把后端 token 传给浏览器、写入 URL 或用开放静态共享凭据代表所有用户。MCP 协议 session ID 不授予控制权。

## 本机工作台

`workbench serve [experiment]` 启动本机 HTTP API，`workbench run experiment` 直接执行一次相同的实验。
experiment 可以是包内短名、Python 模块名或 `.py` 文件路径。省略 experiment 时只浏览历史。
两种方式都支持 `--root`、`--project`、`--name`、重复的 `--param KEY=VALUE` 和 `--stop-timeout`；
VALUE 优先解析为 JSON，不能解析时作为字符串。serve 另有 `--port`（默认 8080）、
`--web-dir` 和 `--open`（要求指定 web-dir）。
前台由 `lia-hub/web` 维护，不包含在 Workbench wheel 中；
指定 `--web-dir lia-hub/web/dist` 可同时托管页面与 API，省略时仅提供 API。

内置实验随发行包提供，按需加载：

- [`mock_hold`](lia_workbench/experiments/mock_hold.py)：合成图像、深度、触觉与六维力，独立环境即可运行，没有机器人依赖。
- [`remote_hold`](lia_workbench/experiments/remote_hold.py)：连接指定 robotd 实例，保持测量关节目标；要求机器人依赖。
  参数为 `robot_id`、可选 `endpoint`、`steps`、`instruction` 和 `seed`。Setup 会实际 reset，Run 会下发动作。
- [`lemon_cut`](lia_workbench/experiments/lemon_cut.py)：在实验进程内构造 `franka_lsharpa_rg20`，
  装配 MoveIt 或 PyRoki Policy、感知、手部预设和增益适配；使用现有 Inspect 回合执行。
  驱动、感知服务、规划服务与仿真须事先启动，实验不启动这些进程。

任务专用目录 [`expo-ft`](lia_workbench/experiments/expo-ft/README.md) 通过源码路径组合单左 FR3v2 cap v2.1 部署，
转交内置 `pi05_single_franka` 实验，提供只读观测、只读推理、有限步数运行及独立录制 Home 回位。双臂双 O30 配置仍为骨架。

单左部署 JSON 默认使用 `execution_mode=timed_trajectory`：Policy 侧 RTC 调度生成整段带时间轨迹，本体提交多点 goal 并提供会话续期和停止，实验持续采样与记录。原 Inspect `step` 路径仍可显式选择；其他实验及通用执行核心保持原契约。EXPO 的本地 RTC 同样在进程内使用此本体，远程 RPC 承载推理和完整回合。

EXPO RTC 可通过 `--gello-settings` 注入左 GELLO 和踏板输入。实验先提交保持轨迹并确认新反馈稳定，再建立相对遥操锚点；松开接管踏板后保持，显式恢复时使旧推理结果失效并重新采样。实际轨迹参考按 20 Hz 录入 replay，以 `control_source`、`control_epoch` 和 `is_hil` 区分来源；接管过的回合记录 `human_assisted`。未接管上限为 20 秒／400 步，首次接管后延长到整回合最多 60 秒／1200 步；保持及恢复策略不重置计时，下一回合恢复默认上限。踏板结束回合仍由 Jev／人工复核决定成功，不直接赋奖励。设备输入、停止或轨迹确认异常会中止回合。

一个工作台加载一个实验定义；每次 Setup 创建独立子进程和 Run，进入实验上下文完成准备，然后等待 Run。
Stop 结束本次执行并退出上下文。准备、运行或清理错误都会保留失败证据；下一次 Setup 使用新的 Run ID。
浏览器关闭不取消执行；服务正常关闭会请求清理，服务失联也由 worker 检测。超过停止期限的 worker 被终止，
状态为 `lost`、清理未确认，不能据此宣称机器人已经停止。服务重启不会重放或自动恢复执行。

前台嵌入配套版本的 Rerun Web Viewer，显示步骤流中的相机、深度、触觉、关节曲线与姿态。实时预览显示有界窗口内的事件；历史事件由 Workbench 分页展示并定位时间轴，历史默认布局不打开会读取整段日志的 TextLog 面板。历史保留名称／项目搜索、结果筛选、阶段定位及原生 RRD 下载。
同一记录根目录下的外部 SDK Run 自动进入历史，无需注册或运行服务；它们的进程不由工作台控制。
服务仅绑定 loopback，浏览器不能上传或指定新的可执行文件。每个记录根目录同时只运行一个工作台服务。

## Lemon-cut 实验配置

实验使用 Pixi `default` 环境。`robot_config` 必填，文件必须配置 `franka_lsharpa_rg20`；
实验直接持有本体控制会话，不能同时由 robotd 或另一实验占用同一设备。

| 参数 | 默认值与用途 |
| --- | --- |
| `robot_config` | 本体实例 YAML 路径，必填 |
| `planner` | `moveit`；可选 `pyroki`，不自动回退 |
| `control_hz` | `30`，匹配原始 CSV 的约 33.33 ms 采样 |
| `max_steps` | `18000`，默认频率下最多 10 分钟；达到上限不表示完成 |
| `seed`、`instruction` | 可选回合种子及任务说明 |
| `reset_scene` | 仿真默认 true，通过 SceneControl 重置已经启动的场景；真机禁止启用 |
| `policy_config`、`data_dir` | 可选任务 YAML 与轨迹目录，默认使用 Policy 内置资产 |
| `moveit` | MoveIt 构造参数字典，如 `namespace`、`move_group`、`timeout_s` |
| `pyroki` | `velocity=0.5`、`acceleration=0.8` 的标量绝对限制，以及可选 `start_state_tolerance` |
| `gains` | 仿真默认 `{"node":"/lia_sim","layout":"isaac"}`；真机必须提供控制器 `node`，layout 默认为 `jtc`；可设 `timeout_s` |
| `perception` | 感知超时参数：`timeout_s`、`inference_timeout_s`、`max_capture_age_s` |
| `policy` | 可选 `arrival_timeout_s`、`max_observation_gap_s`、`state_key` |

Setup 加载数据、检查手部预设与增益参数并 reset；Run 才开始感知和下发动作。
切割增益按任务配置切换，退出时先停止本体，再恢复增益并释放资源；恢复失败会使实验失败。
G20 的 20 槽预设通过本体 codec 转成 16 个有效通道，实验不改变原始任务值。

序列完成时 Policy 请求结束回合；日志包含 `experiment_setup` 的解析配置、模型及 digest，
阶段事件、`perception_resolved`、增益应用／恢复、逐步动作／观测及最终 `lemon_cut_result`。
`sequence_complete` 只表示流程完成，`physical_success` 仍为 None；停止确认和 Workbench 清理结果分别记录。
两种规划后端的支持范围由 Policy 声明，软件测试不替代现场的标定、节拍与切割验收。

## RGBDWAM 实验配置

`rgbdwam` 使用 Pixi `default` 环境，在进程内组合 Wuji 本体与模型。
源码位于 [`experiments/rgbdwam/`](lia_workbench/experiments/rgbdwam/)：`__init__.py` 负责装配和取消，
`embodiment.py` 负责二值手代理与模型观测转换。设备采集由本体负责，实验通过 `get_observation()` 读取，
不直接建立 ROS 订阅。`_CancellableWuji` 在推理期间监视取消并停止本体，通过 CommandScope 阻止迟到下发。

| 参数 | 默认值与用途 |
| --- | --- |
| `robot_config` | `data/robots/franka_wuji.isaac.yaml` |
| `body` | 本体配置覆盖；实验将 `control_hz` 固定为 30 |
| `bundle` | `data/models/wuji_head_duet16d_20261013` |
| `model` | BundleRuntime 参数；`device=cuda:0`、`steps=10`、`seed=42` |
| `instruction` | 默认番茄采摘指令；必须已有 bundle 文本嵌入 |
| `head`、`depth_key`、`depth` | 头部 RGB 与对齐深度选择，配置优先级及转换规则见 [Policy 输入约定](../lia-policies/lia_policies/rgbdwam/README.md#integration-status) |
| `presets` | 按 `left/right`、`open/grasp` 覆盖 20 关节姿态；未提供项使用实验内默认值 |
| `replan_steps` | 24；每次执行 32 步预测中的前缀，可取 1–32 |
| `max_steps` | 300；达到步数上限不表示任务成功 |
| `seed` | 可选场景 reset 种子，与 `model.seed` 独立 |
| `reset_scene` | 仿真默认 true，真机默认 false 且禁止启用 |

Setup 加载模型并 reset 本体，Run 才开始推理与下发。模型每个执行步接收头部 RGB-D 与实测 16D 状态，
按执行步维护历史；相机可低于 30 fps，不建立连续帧缓存。步骤记录保留全部已配置相机和原始深度，
推理事件保留所用样本身份及来源时间。Run 的 16 MiB 单条默认上限覆盖当前 Isaac 三路 RGB 加头部深度。

## 编写实验

实验模块只需提供普通 `experiment(config)` 函数，返回上下文管理器。进入上下文负责准备，返回可迭代的记录字典，
每次迭代提交一次 log；退出上下文释放资源。配置是可序列化的 JSON 对象，准备时保存快照。
工作台已经建立当前 Run；准备和清理期间可以直接调用 `wb.log`，实验内部不再调用 init／finish。

```python
from contextlib import contextmanager

@contextmanager
def experiment(config):
    def records():
        for step in range(config.get("steps", 10)):
            yield {"value": step}
    yield records()
```

无须单独定义 Deployment 类型或注册字符串工厂。包外文件使用普通 Python import 共享代码；
通过 `.py` 路径加载的入口源码副本保存在对应 Run 目录中；模块入口记录模块名，依赖版本和模型身份仍应显式记录。
使用设备的自定义上下文必须在 finally 中清理；阻塞操作应有超时，以便及时响应取消。
取消在记录迭代之间协作检查，无法中断任意 Python 调用；兜底终止不保证资源清理。
实验可调用 `lia_workbench.execution.cancelled()` 在长操作之间检查停止请求；
该函数只读取当前执行上下文，在普通外部脚本中返回 False。

机器人组合可直接返回可选适配器的
`episode(make_body, make_policy, scene, *, max_steps=200, seed=None, controller=None, approver=None, operator_input=None)`：
它延迟构造本体和 Policy，使用 Inspect 兼容性检查与 Controller，执行 reset／step，并在退出时 stop／close。
`make_policy(body)` 可以读取本体描述。时间控制由本体负责；非法动作直接拒绝，不隐式裁剪。
Lemon-cut 实验显式接入本体提供的限位 Approver，容差与修正记录由本体负责。
它记录 reset、动作／观测、reward、终止信息与独立的 stop 确认，不自行评分。
它在准备阶段和推理／审批返回后检查取消，在 reset／step 前再次检查；已发出的调用仍由本体负责完成或停止。
复杂 Task 或完整 Inspect eval 可以在自己的实验上下文中组合，不要求改动工作台。

回合结束和 Policy 上下文遵循 Inspect rollout 的以下语义：

- 在审批前读取动作的 `meta["request_stop"]` 和可选 `stop_reason`。执行该动作后结束回合，
  记为截断，默认原因 `policy_stop`；审批器改写 meta 不会擦除或新增这个请求。
  本体返回的 terminated／truncated 优先于 Policy 请求，Policy 请求优先于步数上限。
- 正常结束时增加一条 `event="episode_end"` 记录，包含 `steps`（实际执行动作数）、
  `terminated`、`truncated`、`termination_reason`、`operator_judgement` 和 `operator_note`。
  达到上限时 `truncated=True`、原因为 `max_steps`。每条 step 仍保留本体原始返回值；
  `episode_end` 不表示任务成功，也不替代后续 stop 确认。异常或取消不会伪造正常回合结束记录。
- 传给 Controller／Policy 的 Observation 副本在 extra 中加入从 0 开始的 `env_step` 和 `approvals`，
  保留本体其他 extra 字段。审批器返回新 Action 时记录 `{t, detail}`；
  detail 为 `clamped`／`delta_clamped` 标记，未提供这些标记时为 None。
  反馈累积到下一次实际推理，执行缓存动作不会消耗反馈。推理边界沿用 Inspect Controller 的
  `_controller_inferences` store 约定；原生 Controller 已遵循该约定。
- 可选 `operator_input` 使用 Inspect `OperatorInput` 协议；开始时调用 `begin_trial()`，
  每步以非阻塞 `poll()` 收取输入，退出时调用可选 `end_trial()`。
  消息记录为 `operator_message`，并通过 extra 的 `operator_messages` 传入，
  每项为 `{t, text, source}`，同样按推理边界消费。未配置输入时不额外添加该字段。
  操作员结束请求在下一次下发前终止回合，原因为 `operator_end`，可附带人工判定与备注；
  输入异常会发出警告并停用该输入。前台目前没有操作员消息输入控件。

`approval`／`operator_message` 事件中的 `t` 与 Policy 的 `env_step` 是控制步；
SDK 记录 step 还计入 reset 等事件，两者不能混用。本 helper 自行实现单回合循环，
不自动运行 Inspect Task／scorer、派生 trial seed、调用 Task 绑定钩子或生成原生 EvalLog。

## 开始记录

```python
import numpy as np
import lia_workbench as wb

run = wb.init(project="grasp", name="eval-001", config={"seed": 42})
wb.log({"score": 0.95, "depth": np.zeros((16, 16), dtype=np.uint16)}, step=0)
wb.log({"event": "completed", "success": True})
wb.finish()

print(run.path)
for record in wb.read_records(run.path):
    print(record.sequence, record.step, record.data)
```

`init(*, project="default", name=None, config=None, dir=None, metadata=None,`
`max_pending_bytes=64*1024**2, max_record_bytes=16*1024**2, max_pending_records=256, close_timeout_s=5., review=True)`
返回 `Run`。它在 `dir` 下创建唯一 `run-<UTC时间>-<UUID>` 目录；默认根目录为 `$LIA_HOME/runs`，
未设置时为 `~/.lia/runs`。文件名是 `records.rrd`，可通过 `run.dir`、`run.path` 获取。
`run.id/project/name/config/state` 可读取；配置在初始化时保存独立快照，读取 config 返回副本。

- `log(data, *, step=None, timestamp_ns=None, clock_id=None, metadata=None)` 提交一条记录；
  `run.log(...)` 与模块级 `wb.log(...)` 相同。data 和 metadata 都是字符串键映射。
- 每个进程只有一个活动 Run；重复 init 报错，finish 后可创建下一个。没有活动 Run 时 log 报错。
  fork 后继承的 Run 不能使用，子进程可以自行 init。
- 自动 step 从 0 开始，随后为已使用最大 step 加一。显式 step 是非负整数，可以重复或回退；
  每次调用单独保存，不按 step 合并。实际写入顺序由 sequence 决定。
- 来源时间 `timestamp_ns` 与非空 `clock_id` 必须同时提供或同时省略；来源时间可以为负或回退。
  它与记录器 Unix 接收时间 `recorded_at_ns` 分开保存，各传感器自己的时间仍放在数据中。
- `finish(exit_code=0)` 等待写入、同步和文件发布；`run.finish(...)` 也可使用。
  0 对应 `finished`，非零对应 `failed`，None 对应 `closed`（结果未知）。成功关闭可以重复调用；
  没有活动 Run 时模块级 finish 无操作。该状态不替代调用方记录的任务评分或成功条件。
- Python 正常退出时尽力完成尚未关闭的 Run，结果记为未知。不接管信号、`sys.exit` 或异常钩子；
  强制终止不能保证完成文件。需要明确结果时在自己的异常处理里调用 `finish(exit_code=...)`。

`read_records(path)` 按提交顺序返回 `Record`，不按来源时间或 step 排序。
`read_metadata(path)` 返回 `{format_version, metadata, completion}`；Run 的文件 metadata 含
`run`（id、project、name、config、created_at_ns）和 `user`（init 的 metadata），completion 含
`exit_code/state/finished_at_ns`。

## 数据与写入保证

支持 None、布尔、整数、浮点、字符串、bytes、字符串键映射、list／tuple 和 bool／整数／浮点 NumPy 数组。
保留数组 dtype、字节序、shape、NaN／Inf 和数值；不缩放或有损转换图像，不支持任意 Python 对象或 pickle。
单位、坐标系、标定和业务字段由调用方显式记录。

独立记录进程把字段映射为 Rerun 原生图像、张量、曲线和可查询组件，文件编码、压缩与写盘交给 Rerun。log 只构造有界描述符，将原始数组复制到预分配共享缓冲，
然后以非阻塞消息提交；不等待消费者、磁盘或队列空间。返回后可修改或复用输入数组；调用期间不要并发修改输入。
通用业务字段使用按值类型分组的 Arrow `path/value` 表；配置键是数据，不为每个键注册新的 component。数组使用原生 Image／Tensor，保持可查询和精确读回。
每个 Recorder 同时只允许一个生产调用，竞争立即报错。快照复制仍有 CPU 和内存开销，不承诺硬实时期限。

Linux 运行时使用 `/dev/shm` 匿名文件映射和 Unix 消息套接字，启动时预分配共享容量。
`max_pending_bytes` 包括尚未确认写入的快照及结构开销，默认 64 MiB；Run 的 `max_record_bytes` 默认 16 MiB，直接构造 Recorder 时默认 8 MiB，
`max_pending_records` 默认 256。单条结构最多 4096 个值、32 层、64 KiB 描述符，映射键最多 256 字符。
超限在复制大数组前拒绝；超过容量、非法数据、消费者退出或写入失败会锁存错误，log／finish 抛出 `RecordingError`。
不静默丢帧、不覆盖未消费数据，也不回退到同步写盘。消费者挂起时剩余容量仍可使用，耗尽后立即报错。

初始化握手最多等待 10 秒；finish／close 的消费者排空和退出等待由 `close_timeout_s` 限制，默认 5 秒，
超时终止消费者并保留 partial。启动和关闭放在控制循环外，调用方先停止、清理设备，再关闭记录。
Workbench 实验沿用记录失败后退出并清理的策略；记录器本身不取得设备控制权。

写入期间文件为 `records.rrd.partial`。全部写入、完成索引并 fsync 成功后才发布最终文件；
失败保留 partial，读取器拒绝将它当作完整记录。已有文件不覆盖，`.partial` 是保留后缀。
读取检查版本、完成标记、批次边界、序号和数量；完整遍历才完成这些检查。容器的结构校验由 Rerun 负责，不承诺检测任意载荷位翻转。
文件完整仅表示接受的数据写完，不表示设备连续采样或任务成功。

Run 目录另有 `run.json` 描述，工作台执行还有 `execution.json`。`visualization.json` 保存独立预览进程的连接地址、处理数和丢弃数。
预览使用独立进程与有界共享缓冲；慢、挂起或退出的 Viewer 不阻塞持久记录。RGB 预览使用原生 Image，最长边 640 像素；持久文件保留原始像素。预览不维护视频编码器或关键帧状态，窗口外的图像可独立丢弃。
实时代理只保留 128 MiB 的历史窗口，晚连接不保证能看到开头，完整历史直接打开同一份 `records.rrd`。
记录进程为 SDK 批处理持有独立快照，按 128 MiB、1024 条或 2 秒的阈值排空；共享槽位确认后可复用。SDK 文件索引随 chunk 数量增长，不能把短记录内存表现推定为长记录的上限。
UI 状态文件不作为原始数据依据；完整 RRD 可以恢复 Run 描述和退出结果。文件发布后的收尾错误仍会保留在历史结果中。
运行中状态使用本机 Linux 进程身份校验；进程消失后显示未知／失联，不能把遗留 running 字段当作存活证据。
未配置的目录不会被自动扫描。

Python 调用方也可使用 `lia_workbench.history.History(root)` 的 `list/get/records/series/file` 查询接口；
记录分页只转换当前页的展示数据，原始数组通过 RRD 读取接口获取。原始记录深分页仍需扫描文件；
已生成复核的事件和曲线查询使用无图像的事件索引。

需要指定单个文件时，可用低层接口 `Recorder(path, *, metadata=None, ...)`，容量与关闭参数和 init 相同。
调用相同参数的 `recorder.log(...)`，最后 `recorder.close(metadata=None)`；close 的 metadata 是完成描述。
低层 Recorder 不自动分配 step 或注册退出清理，由调用方显式关闭。

## Run Review

Run 关闭后默认由独立进程生成摘要与事件索引。`review=False` 禁用自动生成；
`review={"videos": True}` 另行生成各相机和拼接视频。
`workbench run`／`serve` 对应选项为 `--no-review`、`--videos`。
媒体导出需要包的 `review` extra；仓库的 default、recording Pixi 环境提供这些依赖。

新链路生成的 Run 可以离线重建，命令接收 Run 目录路径：

```bash
pixi run --locked -e recording workbench review "$RUN" --videos
pixi run --locked -e recording workbench inspect "$RUN"
pixi run --locked -e recording workbench inspect "$RUN" --events --event planning_failed --json
```

`inspect` 不重建产物，`--events` 支持 `--event`、`--stage`、`--offset` 和 `--limit`（1–100）。
`review --partial` 仅诊断已验证的记录前缀，摘要报告错误和有效记录数；普通读取仍拒绝未完成文件。
视频导出要求完整记录。尚未写入有效 RRD 文件尾的崩溃产物可能无法诊断，不能把空诊断结果当作完整记录。

| 产物 | 职责 |
| --- | --- |
| `records.rrd` | 原始记录，复核和导出不会改写 |
| `models/<摘要>.zip` | 准备阶段自动保存的原始模型资源；记录进程导入几何，完成后的 RRD 查看不依赖此附件 |
| `run.json` | Run 的身份、配置、记录生命周期快照 |
| `execution.json` | 工作台执行进程的阶段、退出错误和资源清理状态 |
| `review/status.json` | 后处理的 pending／running／complete／failed 状态，与任务结果分离 |
| `review/summary.json` | 执行、序列完成、物理成功、停止确认、清理、存储的独立结论；阶段、错误、时序、数据质量、来源身份与产物索引 |
| `review/events.jsonl` | 带 sequence、step 和时间的事件，图像替换为尺寸描述；保留动作与反馈数值 |
| `review/videos/*.mp4`、`*.jsonl` | 各相机和 mosaic 视频，以及记录序号到播放时间的对应 |
| `visualization.json`、`visualization.log` | 可丢弃实时预览的状态、连接地址和错误 |

工作台先清理设备、关闭记录并保存最终执行状态，再启动后处理；SDK 调用方负责在 finish 前停止设备。
finish 不等待视频编码。后处理失败不改写执行结果；可使用 review 命令重试，已有摘要仍可查询。
多个生成请求通过文件锁互斥，文件完成后原子替换。派生产物可删除重建。

摘要不会把正常退出等同于物理成功，缺失的停止、清理或任务结论显示未知。
阶段和操作由 `*_started`／`*_completed`／`*_failed` 及 operation_id 关联，未闭合操作保留 unfinished。
动作与反馈误差是观测时的残差，不是到位判定；维度顺序、单位、成功标准由实验或 Policy 提供。

视频保留来源时间间隔，重复来源时间戳只保留一个编码帧，所有记录关联仍写入时间索引。
来源时间缺失、回退或换域时相机视频使用记录时间并明确标记。最后一帧展示 1/30 秒。
mosaic 展示一次观测中的相机快照及各自时间，不保证同时采样。当前媒体导出支持 uint8 RGB／RGBA。
Rerun 的 `sequence` 时间轴关联动作、反馈、阶段与各路图像；来源时钟另存为独立时间轴，reset／时间回退使用不同 epoch。
模型未记录时不生成姿态。准备阶段提供的模型资源由记录进程导入 RRD；完成后的文件包含几何，可脱离源码和模型附件查看。
缺失附件、资源条目或摘要不一致时，模型状态明确报告缺失；关节仍可显示，不能把它当作完整几何。历史缺资源记录不自动补全。
历史直接使用 `records.rrd`，不生成另一份 `view.rrd`。阶段和事件按钮定位 Rerun 时间轴。
HTTP 接口为 `GET /api/runs/{id}/visualization`、`/review`、`/events`、`/artifacts/{path}`；原生记录下载和视频支持 Range。
Python 对应 `History.review/events/artifact`。曲线字段支持数组索引，例如 `action/0` 和
`observation/state/joint_pos/0`，从完整时间范围抽样，返回最多指定数量的点。

## 可选 Inspect 适配

安装 Inspect 的环境可以显式导入适配器；通用写入和读回不依赖它：

```python
import lia_workbench as wb
from lia_workbench.integrations.inspect import observation_data, observation_from_data

# observation 是调用方已取得的 Inspect Observation。
def log_observation(run, observation):
    run.log(observation_data(observation))

def read_observations(path):
    for record in wb.read_records(path):
        yield observation_from_data(record.data)
```

适配器保留 Observation 的 `images/state/instruction/image_times/state_time/extra` 六个字段，
因此可保存封装后的深度、触觉图像与六维力。转换本身返回字段引用，log 才获取快照。
需要模型描述时，在准备阶段调用 `integrations.model.stage_model(dataclasses.asdict(body.model), directory=run.dir)`，
将返回值放入 `experiment_setup` 或 `robot.prepared` 事件的 `model` 字段，另记录 `model_digest` 和 `joint_names`。
使用模块级 `init()` 的实验可省略 directory。该调用自动保存并复用资源附件，事件只携带 URDF、资源位置和摘要，
不把整个资源包送入有界记录队列。不要在逐步控制循环调用它；普通 `log()` 不增加文件读写或资源压缩。
临时可视化 URDF 的路径改写只发生在记录／预览进程中，原 URDF 和规划 digest 保持不变。
episode 另记录控制器、审批和动作的开始／返回／失败，使用 operation_id 和 observation_id 关联。
审批事件保留修改前后动作，动作调用返回不代表设备已到位。Lemon-cut 实验补充关节描述、轨迹摘要、
规划与感知事件；通用复核不依赖该策略。

## 原生 Rerun 与旧文件导入

SDK 与 Web Viewer 固定为 0.39.0。`records.rrd` 使用原生 `Image`／`DepthImage`、`Tensor`、`Scalars`、模型变换及事件；其他业务字段是具备稳定 Arrow 类型的可查询组件。
`/lia/records` 保存记录字段，数组使用原生组件并保留 dtype 和 shape；`/lia/description`、`/lia/completion` 保存初始化与完成描述。
批处理边界用于有界、按提交顺序读回。不把整个 Record 序列化成私有二进制载荷；直接打开文件即可查看业务数据。
Rerun 保存容器与原生组件，Workbench 保有字段含义、来源时钟与任务关联。

当 `observation.extra["sensors"][name]["sample_id"]` 提供稳定的样本身份时，RGB、tactile 图像和深度图默认只写一次连续复用样本的载荷，每条 observation 保留原生组件关联；无身份图像仍完整保存。不同身份即使像素相同也分别保存，reset／epoch 不跨回合引用。`sample_id` 对应的像素、尺寸、类型和来源元数据须一致；复用前检查尺寸、类型、来源元数据与单位，冲突使记录失败。该优化不改变 RPC 数据传输和控制侧快照复制。

深度图位于 `observation.state[name]`，通过同名传感器元数据 `kind="depth"` 识别，兼容既有 `state.depth`。支持 H×W 或 H×W×1 数组；触觉深度图也使用此契约。`unit` 优先读取传感器元数据，缺失时读取 `observation.units[name]`；`mm`／`m` 用于原生 `DepthImage` 的显示比例，不转换数组值。展示与读回复用同一份深度载荷，不额外保存 Tensor；每路深度图有独立来源时间和二维视图。

Lia 记录格式版本为 1，支持图像与 state 深度字段的关联。`read_records()` 恢复完整数组和来源时间，只保留每路最近图像的有界缓存；错误引用和不支持的版本明确报错。原始像素保持无损，不增加私有图像 codec。实时预览独立传递图像快照，不复用持久记录的去重状态。

记录格式尚未公开使用，当前版本统一命名为 v1；开发期旧 RRD 和 Lia MCAP 不提供兼容读取或转换入口。

## 范围与源码

根 Pixi 的 `recording` 环境提供独立 SDK 与测试，`default` 提供机器人集成。
源码入口为 [`run.py`](lia_workbench/run.py)、[`record/`](lia_workbench/record/) 和
[`integrations/inspect.py`](lia_workbench/integrations/inspect.py)。执行、历史与前台分别见
[`execution.py`](lia_workbench/execution.py)、[`history.py`](lia_workbench/history.py)、
[`server/`](lia_workbench/server/) 和 `lia-hub/web/`。

当前 Run 是记录会话，工作台管理单次实验执行。批量测评调度、统一 EvalLog schema、旧 Journal、
遥操、连续采集和 Hub 上传尚未实现。OpenPI 的 52 维双臂适配仍需按实际模型契约接入，
不能用现有 LIBERO 的 7 维适配代替。
保留的 benchmark 和 Policy 仍需迁移旧运行时接口。
