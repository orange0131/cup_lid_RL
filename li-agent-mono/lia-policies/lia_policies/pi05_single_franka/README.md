# pi0.5 / 单左 FR3v2

适配既有 `rtc_inference_v21` 的 cap v2.1 模型：两路 RGB、按名称重排的七维实测关节和原始任务文本，输出七维绝对关节目标。模型服务独立运行，Policy 不启动设备或加载权重。

`SingleFrankaConfig` 固定模型采样周期为 0.05 秒、客户端控制为 20 Hz；模型内部 padding 为 32 维，线上返回严格的 `50×7` 动作。握手校验 checkpoint 路径、配置名、asset ID、horizon、pi0.5/discrete-state 标志及 prompt 哈希。模型服务没有声明动作频率，部署还需核对训练配置及 20 Hz 数据集；握手不能证明权重文件内容或训练来源。

输入字段为 `observation/image`、`observation/wrist_image`、`observation/state`、`prompt`。相机默认映射 `cam0` 与 `cam1`，按原客户端的 OpenCV `INTER_AREA` 实现做 224×224 RGB letterbox；关节按 `left_fr3v2_joint1…7` 排序，模型输出再恢复本体声明的顺序。拒绝缺失、未来或过期的来源时间，默认关节 0.3 秒、图像 0.5 秒。

`act()` 每次返回一个 Inspect `Action`。后台单线程调用推理，待推理观测和结果各保留一个最新槽位；主控制线程继续检查反馈。动作块按观测来源年龄拒收、按播放周期自适应丢头，在当前窗口执行到 `refill_ratio` 时接纳新块；首块超时、饥饿超时、推理失败与持续跟踪偏差导致实验失败。保留原训练包络及连续三次越界中止。

`step` 执行模式通过 Embodiment `step()` 逐点下发。窗口内部按时间插值，并限制每控制步增量；本体另限制设备速度和硬限位。`speed_scale` 拉伸模型时间轴，控制循环仍为 20 Hz。

`timed_trajectory` 执行模式复用 `submit_observation()`／`take_ready()` 的异步推理，由 `rtc.RtcController` 处理动作块而不调用 `act()` 生成单点目标。首点为实测位置，后续模型点间隔为 `0.05 / speed_scale` 秒；`lead_time_s` 默认 0.02 秒，由设备适配器加到所有时间点。按 `max_joint_step` 细分相邻点但保留总时长，在整段轨迹（含 lead time）的 60% 处刷新。跟踪误差参考是已接受轨迹按提交时刻求值的目标；陈旧块、包络拒收和待接受块都不能重置饥饿计时。`send_timeout_s` 默认 3 秒。ROS、goal 接受与执行状态、控制续期和停止由调用方与本体负责。

轨迹模式仍使用本体声明的设备限位；本体检查段间平均速度和提供的速度值，超限拒绝并要求显式降低 `speed_scale`，不自动拉长时间。细分不是限速，也不证明控制器插值内部的峰值或真机跟踪效果。普通模型服务不提交非零 committed prefix；Sharpa 的显式前缀协议见下文。

来源时间对齐的 RTC 接续继承上一段命令的位置和速度，并保留重叠时间内的旧参考。实测跟踪偏差按 `track_error` 与 `track_hold_s` 监控，偏差超过 `track_error` 的新块拒收；每周期位移与样条峰值速度约束作用于命令轨迹。接续不会把旧参考重定位到实测位置，也不更改终点到位条件。

短执行窗口从 `handoff_blend_steps` 开始尝试衔接，必要时搜索到执行窗口末点；过渡后的目标修正仍受 `max_velocity_correction_rad` 限制。若窗口内没有满足限速和限位的连接，则继续在剩余模型预测上寻找可达的未来点，按该点原有的来源时间生成三次 Hermite 连接，只执行连接的前 `execute_steps` 步。未来点不被提前塞入当前执行窗口，模型时间轴不顺延；后续块从已提交参考继续重规划。整条候选连接及实际提交的短前缀／减速保护都必须通过速度极值与位置包络检查；剩余预测仍不可达时拒收。此扩展仅用于来源时间对齐且截断模型窗口的路径。

自适应连接记录 `adaptive_bridge=true`、`bridge_steps`、`bridge_seconds`、`bridge_goal_source_time_s`、目标位置／速度及 `bridge_model_deviation_max_rad`。`bridge_steps` 可大于本次 `execute_steps`，表示连接曲线的目标时间；`bridge_model_deviation_max_rad` 是过渡相对前段模型点的偏差，与过渡后尾部的 `max_velocity_correction_rad` 分别记录。

来源时间对齐且 `execute_steps` 截断模型窗口时，补充时刻按 `execute_steps / control_hz × refill_ratio` 计算，不包含重叠段或停止保护。普通连接的窗口末速由下一模型点参与估计，自适应连接取连接曲线在该时刻的速度；窗口之后另附 `handoff_blend_steps / control_hz` 秒的恒减速保护尾段。下一块正常接续时继承运动中的参考，缺块时沿保护尾段减速到零并保持。尾段不继续执行额外模型预测，停止距离和整条样条仍须通过设备限位与峰值速度检查。模型剩余窗口不足以估计末速时保留零末速。日志中的 `model_window_end_s`、`fallback_brake_s` 和 `refill_after_s` 分别记录模型窗口终点、保护尾段时长和补充时刻；`TimedPlan.duration_s` 包含整段停止保护。

调用方注入 `source_now`，与 Observation 的来源时钟相同；时延和后台调度使用单调时钟。`infer_chunk()` 可在未启动异步 worker 时做只读推理检查。`close()` 关闭 WebSocket 唤醒阻塞推理并限时回收线程。一个 Policy 实例只运行一个回合，实验取消与设备停止由调用方处理；任务成功仍须人工或任务专用判据确认。

`transport.py` 复现原客户端的 OpenPI msgpack-numpy bytes-key 信封，复用根 Pixi 环境已有的 `msgpack`、`websockets` 与 OpenCV；不导入 `openpi-client` 或 GPU 模型依赖。

`home.py` 读取录制的左臂七维 rad 目标，严格校验 schema、side、关节顺序与设备限位；生成与参考回位路径相同的余弦关节插值，默认 8 秒、20 Hz 时间点，不调用模型或改写指定时长。部署层负责通过本体提交轨迹、等待接受和执行结果，并用结果之后的新鲜关节反馈验证最大残差；回位不使用推理动作的示教包络裁剪。

`HomeConfig.hold_other_joints=True` 显式允许在包含七维左臂的具名动作空间中回位，其他关节必须提供有限且在设备限位内的实测起点，并在整条轨迹中保持该位置。默认仍要求七维动作空间。Franka＋Sharpa 部署选择此模式，按本体的 30 Hz 生成 29 维轨迹；回位目标文件只包含操作者指定的七个机械臂角度，不定义手部 Home 目标。

显式指定 `HomeConfig.joint_names` 可对具名关节子集生成同一余弦到位轨迹，未指定的坐标保持实测起点；默认仍为七维左臂。`sharpa.hand_preparation()` 校验模型动作包络、设备限位及速度上限后，将第一步手部预测转换为这个具名目标，时长至少 1 秒，满足余弦轨迹的峰值速度限制。部署层单独执行手姿准备，成功后停止并退出，不自动进入模型回合。

Policy 不直接访问 ROS。部署调用方在 `expo-ft` 中组合 `lia_robots.robots.franka_single`：只读模式使用 `FrankaObservationSource`，执行模式使用 `RosEmbodiment`，通过当前 Python 环境的 rclpy 订阅标准反馈／图像并调用 `FollowJointTrajectory`。驱动由同环境的 `expo-hardware` 入口启动；客户端没有 Docker 调用、外部 ROS underlay 加载或驱动回退路径。

## 左 Franka＋Sharpa 模型契约

`sharpa.SharpaConfig` 为 `cap_franka_15000` 单独定义 29 维、30 Hz 的模型契约，复用同一 Policy 和 RTC 控制逻辑。实测位置按左臂 7 维、左手 22 维排列，填入训练原始 58 维状态的 `0:7` 与 `14:36`；剩余速度槽填零且模型不读取这些槽。模型关节名 `left_fr3_joint1…7` 显式对应本体 `left_fr3v2_joint1…7`，Sharpa 关节按 checkpoint 的具名顺序核对。

服务端负责仅对机械臂作 delta／absolute 变换，手部始终是绝对关节角；线上动作严格为 `50×29` rad。客户端验证部署身份文件及 norm stats 摘要、关节顺序、采样频率、prompt 和动作语义。包络取新 checkpoint 的 29 维状态分位数，仍使用原有越界阈值。RTC 根据观测来源时间对齐新动作块，执行轨迹保留 30 Hz 模型时间轴。

RTC 保留最近一次动作拒收原因。首块等待超时时报告该原因；速度衔接拒收还记录所需峰值速度最接近上限的候选中的受限关节、允许速度和起始偏差。该诊断不更改采样时间、限速或拒收规则。

`sharpa_transport.SharpaPrefixClient` 识别模型服务的 `rtc_prefix_protocol=1` 握手。启用时，Workbench 每个已接受执行窗口最多保留一个未消费的推理请求，按服务声明的推理预算提前请求下一块。`guidance.RtcReference` 按具名坐标和新观测时间采样已接受轨迹，生成 29 维绝对前缀；仅在本体确认接受后更新这份历史。第一块、只读推理和手姿准备显式使用零前缀。模型端使用 checkpoint 训练的干净前缀条件化，客户端核对响应的旧推理 ID、观测时间、长度及物理坐标前缀，拒绝超出 10 步训练范围的请求。

采用动作块时还检查前缀是否来自当前已接受轨迹、是否覆盖交接重叠结束时刻；分别记录 `rtc_prefix_reference_stale_rejected` 和 `rtc_prefix_coverage_rejected`。拒收不重置饥饿计时。日志保存 `rtc_prefix_request`、模型确认 `rtc_prefix` 和提交的 `rtc_prefix_length`／`rtc_prefix_source_inference_id`。前缀约束不更改 30 Hz、8 步执行窗口、限速、到位条件或控制器增益；C1 接续仍不构成加速度或 jerk 的硬边界。

## Jev 杯盖 reward

`jev_reward.py` 提供历史采样、OpenRouter Decisions 传输与保守结果解析，不驱动设备。问题定义及模型参数位于 `data/rewards/single_franka_cap.jev.json`，成功定义为杯盖对准目标杯口并落座，允许末端继续接触。阶段编号只是诊断标签；小奖励由独立的 `milestone_lift`、`milestone_at_cup` 问题判定。

`History` 保留七维实测关节、来源时间和两路 RGB；20 秒请求取 0、2…18 秒和 18.5、18.6…20 秒，共 26 时刻／52 图。每张 JPEG 为保持比例补边的 448×280，以满足 Jev 的图像下限；不复用模型 224×224 图。近期缺帧、来源时钟异常或相机／关节时间差超过 100 ms 会拒绝评分。更长回合最多保留 20 个早期关键帧和 16 个近期帧，实际早期采样间隔写入请求，历史期限为 120 秒。

成功要求 `phase=5` 和 `outcome=success` 的选项概率都达到配置阈值（默认 0.9）；可靠的未完成结果返回终端奖励 0，未知、矛盾或低置信结果返回 `reward=null`。稳定落座使用最近至少一秒图像确认；这些阈值尚需独立成功／失败样本校准。关节状态和已提交目标不能代替视觉落座证据。

两个里程碑每回合各奖励一次：杯盖明确离开原支撑面并随左臂运动为 `lift=0.1`；拿起后杯盖到达目标杯口附近／上方、进入对准范围为 `at_cup=0.2`。初始已处于该状态不计分，单纯接近或接触不计分；后续失误不撤销已确认的进展。最终落座另加 1.0，最高回报 1.3；仅有进展的回合保持 `success=false`。

里程碑问题要求选择首次明确确认的历史帧，另有 `not_reached`／`unknown`。解析器累加非初始帧的互斥选项概率，以累计达到 0.9 的最早帧作为保守确认时刻；该时刻不是精确物理发生时刻，早期关键帧间隔可能为 2 秒。概率是模型输出，尚未做经验校准。杯口奖励还要求先有拿起证据；未知终端结果整回合排除，包括里程碑奖励。`reward` 字段保留终端 0/1，`milestone_events` 单列小奖励，`episode_return` 为二者之和。

Workbench 将确认帧的来源时间映射到当时最近一次已提交命令，随终端观测发送 `transition_index`；EXPO 在插入 replay 前回填该步奖励。协议握手要求 `deferred_reward_protocol=1`，服务端拒绝重复事件、越界索引或与任务配置不符的金额。回合结束后统一请求四个问题，仍只发送一份历史图片。

`DecisionsClient` 固定发送到 OpenRouter Decisions HTTPS 地址，设置 images 与 long-context headers，超时或 HTTP 错误不自动重试、不伪造零奖励。密钥先读进程环境，再读本地 `.env`，不执行文件内容，不写入请求 JSON。Workbench 实验负责独立采样、确认停止、终端评分及结果与回合绑定。云端调用不放入 20 Hz 控制步；同一终端结果只消费一次，未知回合不进入训练 replay。

### 双杯盖与 Sharpa 奖励

`data/rewards/single_franka_two_lid_sharpa.jev.json` 对应 `cup_franka_10000`，29 维、30 Hz、每轮 120 秒。实际目标是同一套三件叠放：先将大银盖体盖到右侧透明杯口并释放放稳，再用小银帽封住大盖体顶部开口；两盖须独立稳定至少 1 秒，透明杯未倒。两个银色部件不是两个目标杯。

当前版本 `two_lid_sharpa_jev_v4_review` 要求每轮由操作者确认成功、失败、杯倒或丢弃。真实回放中自动视觉判定尚不能可靠接受成功回合，因此 `review_all_outcomes=true`；`milestone_rewards_enabled=false` 使未经验证的阶段分不进入 replay。当前生效的任务终端奖励为成功 +1、失败 −0.5、杯倒 −1，另计服务器的机械臂运动惩罚。配置中的拿起／放稳／空抓／掉落事件保留用于校准诊断，尚不参与训练。原始 Jev 回答、有效人工结论及其来源分别录制。

`History` 接收显式任务和 29 个关节名，按原始图像／状态时间在 100 ms 内对齐。120 秒请求保留每 2 秒的早期历史、末尾 1.5 秒的 10 Hz 双视角，并为最近时刻增加固定主相机目标区域放大图及两张已确认成功参考图；最多 170 张 280×280 JPEG，解码预算小于 40 MiB。ROI 绑定 640×400 主相机，尺寸变化时拒绝沿用该标定。放大只影响评分，策略仍使用原训练视角。参考图仅解释目标外观，不能计为当前回合的时序或进展证据。

`tasks/test_jev/calibrate_sharpa.py` 从真实 RRD（复用运行时对齐）或来源明确的示教采样构造请求，对照显式标签保存逐例回答、拒判和误判报告。成功示教、失败回合与开发时使用的参考图须区分；少量校准样本不能视为独立准确率估计。场景定义、参考图摘要、复核策略、事件依赖、任务及关节顺序均参与恢复契约，改变后须新建训练 run。

## EXPO 本地 RTC 适配

本节原参数对应七维、20 Hz 单臂任务。Franka＋Sharpa 的 RL profile 使用 29 维、30 Hz、H=50 和 8 步编辑／执行窗口；协商 `trained_clean_prefix_v1`，在模型生成时继承最多 10 步已承诺动作，并禁止编辑该前缀。它使用独立 `config.sharpa10000.rl.json` 与模型侧 Sharpa profile，两端校验相同 checkpoint、norm、关节、120 秒回合和奖励契约。其余信箱、轨迹来源核验和失效语义共用。

`expo_transport.ExpoInferenceMailbox` 将 EXPO 网络线程与 `Pi05SingleFrankaPolicy` 的推理 worker 隔离：最多一个请求在途，响应必须匹配 request ID；关闭可唤醒等待，迟到响应不进入下一回合。旧七维适配复用 Policy 的最新观测／动作单槽、按时延丢头、0.6 刷新比例、陈旧拒收、包络和饥饿超时；推理与控制并行，不使用非零 committed prefix。

Sharpa 远端推理可协商 `rtc_stream_protocol=1`。`expo_stream.ExpoStream` 直接推送信箱请求、最新观测并接收结果，回合状态和上传继续使用原 RPC。通道握手绑定 checkpoint／奖励契约、回合 ID、策略 run ID 和版本；旧回合响应、重复结果、断线或图像解码失败使信箱失效并唤醒等待者。图像编码器由实验装配注入，复用机器人 RPC 的 `xor-zlib-v1`；像素保持 RGB uint8，帧序、大小和校验值均受检查，连接之间不共享图像参考。状态更新可复用已校验图像，编辑器继续检查图像来源时效。

该通道声明 `rtc_fixed_prefix_steps=10`，`guidance.RtcReference` 使用固定训练前缀，并将预算预测另记为 `predicted_delay_steps`。固定前缀不改变实际执行期限；采用前仍核对真实来源年龄与接续重叠能否被前缀覆盖。实验关闭实时通道后才发布回合完成，模型服务在同一 GPU worker 中完成安装、预热和推理，活动回合期间不替换权重。

RTC 独立配置要求 checkpoint identity 和配套 delta norm 摘要匹配；线上的观测和执行动作仍是七维绝对关节弧度。服务端负责模型输入减去对应观测状态、模型输出加回同一状态，且回放动作块每一行的未来动作都相对于该行的起始状态转换。

此入口要求普通 EXPOLearner 编辑完整 50 步（replan_steps=50、delay=0），使丢头后保留的动作也在编辑范围内；它不同于 RealTimeEXPOFTLearner 的非零前缀采样。默认 20 Hz、speed_scale=1、完整块执行窗口，自适应丢头下界 2／上界 8、最大块龄 1 秒、刷新比例 0.6、饥饿超时 2 秒，继承既有本地客户端策略。其时延预算仍须用当前服务器测量。
