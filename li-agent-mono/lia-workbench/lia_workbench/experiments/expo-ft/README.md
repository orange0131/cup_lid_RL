# expo-ft

当前执行入口承接 `rtc_inference_v21` 的单左 FR3v2 cap 任务，默认使用 `pi05_single_franka_cap_fullft_v1_20hz_b256` 实验 `junyu_junyu_cap_fullft_v1_20hz_b256_s42_run01_1022_200310` 的 7499 checkpoint、两路相机和 20 Hz 关节动作。归一化资产为 `cup_insert_v1_20hz_300ep`，模型输出七维绝对关节目标。双臂双 O30 的配置骨架继续保留，未进入本次执行链路。

| 文件 | 职责 |
| --- | --- |
| `experiment.py` | Workbench 源码路径入口，转交内置 `pi05_single_franka` 实验 |
| `config.single-left.json` | 现有单臂 checkpoint、机器人配置和 RTC 参数；默认 `probe` |
| `deploy.py` | 资产检查及 Workbench 命令行装配，支持 `check`、`probe`、`dry-run`、`run` |
| `expo_client.py` | 连接 27 的 EXPO 环境 RPC，默认只读 shadow；实现位于 `experiments/expo_rollout.py` |
| `config.example.json` | 原双臂 O30 配置示例，当前不用于单臂部署 |

客户端使用 `expo-ft` 的 Python／ROS 2 Humble，加载 `.pixi/envs/expo-ft` 与 `ros2/install/expo-ft`，Domain 固定为 43。`deploy.py` 通过 `sys.executable` 启动 Workbench，子进程继承同一环境；`expo_client.py` 直接组合相同本体和只读观测源。客户端不启动硬件驱动，也不调用容器或旧驱动脚本；缺失反馈／图像时等待并超时失败。

内置实验接受 `config_file` JSON 文件以及调用参数覆盖；路径按仓库根目录解释。`mode` 为 `probe`、`dry_run`、`run` 或 `home`，省略时只读观测。`robot_config` 指向 `data/robots/franka_single.real.yaml`，推理模式的 `policy` 为 `SingleFrankaConfig` 字段，`policy_uri` 指向外部模型服务，`max_steps` 为有限步数。默认观测／推理检查为 3 步，运行最多 2400 步，Policy 另设 120 秒墙钟期限。示例初次运行使用 `speed_scale=0.25`、`execute_steps=12`。

`deploy.py home` 是独立回位命令，不自动运行推理，也不成为 run 的隐含准备步骤。默认目标保存在同目录 `recorded_left_home.json`，数值来自旧栈的同名录制文件，而非示教起点均值。Home 使用当前 Pixi Python 与 ROS overlay，通过单左本体的轨迹会话提交余弦插值，默认时长 8 秒、首点偏移 0.02 秒；硬限位和设备速度检查继续生效。仅订阅关节反馈，不创建相机订阅或模型连接，不检查 checkpoint／数据集、不自动启动驱动。

可通过 `--home-file` 指定同 schema 的左臂 rad JSON，`--home-duration`、`--home-tolerance`、`--home-timeout` 分别覆盖时长（默认 8 秒）、最大实测关节残差（默认 0.02 rad）与轨迹之后的额外等待预算（默认 30 秒）；配置项分别为 `home_file`、`home_duration_s`、`home_tolerance_rad`、`home_timeout_s`。到位要求 goal 成功且成功之后的新鲜来源反馈满足残差；记录实测移动量、残差及独立停止确认。取消或超时仍走本体保持与清理。此路径为关节空间插值，不提供碰撞规划；运行命令见单左臂 quickstart。

`deploy.py` 的两个部署 JSON 选择 `execution_mode=timed_trajectory`：后台推理返回整块动作，本地 RTC 调度按延迟丢头、构造时间点并在 60% 进度替换多点 FJT goal；主循环仍以 20 Hz 观察、检查并续期控制会话。`max_steps` 在此模式计监控周期，不是已执行的模型动作数。`--execution-mode step` 显式选择原 Inspect 逐点路径；直接调用内置实验且未提供 execution_mode 时也保留 step。`probe` 和 `dry-run` 不受执行模式影响，均不发运动或保持命令。goal 提交、接受、完成及停止分别记录，速度超限不自动拉长轨迹。运行命令维护在单左臂 quickstart。

`expo_client.py` 的 `local_rtc` 也消费此 execution_mode；5999 配置使用同一 `RtcController` 和本体多点轨迹会话。远端仍通过 EXPO RPC 发送整块动作，不下发逐步运动命令。

`probe` 只订阅反馈和相机，不连接模型服务；`dry_run` 额外调用模型并记录原始动作，两者均不 reset、停止或下发机器人命令。`run` 使用框架 Embodiment、Inspect 回合及通用记录，reset 会发送保位指令，退出时先确认设备停止，再关闭推理连接和本体。运行结束不自动判定任务成功。

设备身份 `franka:172.16.0.3`、ROS 端点和相机尺寸来自原部署配置，现场变化时须修改。本体身份只用于 Lia 进程间独占，不配置机械臂网络，也不能锁住不使用 Lia 的旧客户端。不得同时运行两个控制同一机械臂的客户端。

单臂模型仅包含 FR3v2 本体到法兰的运动链，直接取自仓库既有 FR3v2 链，不包含工具、灵巧手、工位安装变换或碰撞场景。O30 的 `franka_O30.py`、`franka_O30.example.yaml` 仍只是双臂双手配置，缺少 codec、真实装配模型和工厂；不能用单臂模型替代。

EXPO 客户端校验任务契约，shadow 仅发送观测和记录服务端动作提议。`--recorded-shadow` 使用明确标记的离线样本；省略时读取现场 ROS。Jev reward 使用 `cap_jev_v3`：证据门槛 0.8，成功 +1、失败 −0.5、杯子倾倒 −1；拿起 +0.1、搬到杯口 +0.2、空抓 −0.1、意外掉落 −0.3 各每回合一次，门槛通过后按固定分值计奖。终端评分后按来源时间回填阶段奖励，train 模式需显式选择 `--reward jev`，先验证模型访问再创建本体；缺少 reward 时拒绝启动。当前服务可用性与现场时序仍须验收。原 `deploy.py` 连接 OpenPI 推理服务，`expo_client.py` 连接 EXPO learner 的环境 RPC，两者协议与端口不同。

完整启动步骤见 [单左臂部署 quickstart](../../../../docs/quickstart/pi05-single-franka.md)。

`config.rtc5999.json` 选择新权重与本地 RTC。`RtcRollout` 的控制线程通过 `begin_trajectory_control`、`submit_trajectory`、`trajectory_status`、`renew_control_lease` 执行完整轨迹，主线程只处理推理信箱与已结束回合分页上传。`reset` 仍需人工准备；回合 ID、请求 ID、完整结果与一次性确认共同约束数据交付。拒绝、未知、接受超时、结束时仍未确认的轨迹和停止失败均排除整个回合。此路径要求 `--reward jev`，原逐步 RPC 入口保留在 `config.single-left.json`。

RTC 5999 继续接收 50 步预测，EXPO 编辑范围保持 50 步；按源时间丢掉过时部分后，每块最多执行 16 步，按 20 Hz 连续衔接。回合最长仍为 60 秒。执行长度包含在双方握手中；服务器与客户端必须同时采用这一设置。服务器的 K=20 调度在轮末完成更新并发布权重，期间机器人已停止，下一轮从更新后的策略开始。此设置需要新的训练 run；模型预测长度没有改成 16。

已完成回合通过 `rtc_poll.episode_encodings` 协商上传格式。双方支持 `rtc-observations-zlib-v1` 时，每页最多 32 条 transition；相邻 transition 中逐字节相同的观测只传一次，两路 224×224 RGB 图像用 zlib level 1 无损压缩。动作、状态、时间戳和奖励元数据保持原值，服务器解压后仍执行完整回合校验。传输只在停止并确定回合保留后进行。旧服务器不请求编码，旧客户端不声明编码，两种情况都保留每页 8 条的原格式。需要切回原传输时，在启动客户端前设置 `export EXPO_RTC_COMPACT_EPISODES=0`；恢复默认用 `unset EXPO_RTC_COMPACT_EPISODES`。

回放以 20 Hz 记录来源观测和提交轨迹在下一周期的参考目标，包含 submission ID、推理 ID、丢头量、提交单调时刻和参考求值时刻。参考目标不是控制器实测 desired 信号，也不是机械臂已到位的证明；完整轨迹与实际关节反馈另存。首块到来前记录 reset 的保持参考，未接受目标不会作为完整回合上传。EXPO 将目标接受等待限制在一个 50 ms 回放周期内，超限排除整个回合；该检查只约束时间不确定性，真实 ROS 参考／实测对齐仍需验收。控制周期错过一个完整 50 ms 周期会中止；推理等待不会占用控制线程。Jev 只在确认停止后调用。低置信或未知判定保留回合等待终端人工复核：`1` 成功、`2` 失败、`3` 杯子倾倒、其他输入丢弃；原始判定保留，最终来源另存 `.resolution.json` 并随 transition 的 `action_metadata.reward_provenance` 上传。人工复核仅决定终端标签，阶段奖励仍使用 Jev 的达标历史证据。

正式 EXPO 固定 `speed_scale=1`，与 20 Hz、50 步编辑／回放时间尺度匹配；服务端握手同时检查执行模式和速度。`deploy.py --speed-scale 0.25` 可用于本地减速验证，不能直接作为同一时间尺度的 EXPO 训练配置。

成功数据由服务端成功回合池使用：5999 在线完成且 Jev 或人工复核确认落座的完整回合自动标记成功，不必另行示教。阶段奖励不产生成功标签；普通 SFT 初始化样本及 `phase=finished` 的 Workbench 运行也不自动成为 RL 成功数据。无可采样成功窗口时保持当前策略、继续采集并等待更新；成功与失败回合均留在 Q 的回放池，得到成功样本后恢复完整 EXPO 更新。
