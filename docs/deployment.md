# 新电脑部署

<a id="dual"></a>

## 双臂盖盖子摇茶 Subtask 14999

本节只适用于双臂工位。后面的单臂 EXPO-FT 配置和启动命令不适用于此工位。控制、推理、硬件输入和原始记录均在本机，执行不依赖训练服务器。29 训练端使用 JAX 四卡 FSDP，只有显式同步会传输数据。

### 本机构建与检查

从新仓库根目录执行。需要本机已有的部署项目和运行环境、Python 3.11 以上、Git 和 rsync。初次构建或原部署更新后，在独立 UI 和执行进程都停止时运行 setup。它复制当前部署代码到忽略提交的 `.local/station`，仅在副本应用补丁，链接本机环境、标定相关配置与权重，并复制 Home 文件。若补丁或模型身份校验失败，先检查源版本。

```bash
bash scripts/dual.sh setup ../franka3-sharpa-pi05
bash scripts/dual.sh check
bash scripts/dual.sh test
bash scripts/dual.sh actor-deps
bash scripts/dual.sh batch-test
bash scripts/dual.sh actor-test
bash scripts/dual_glove.sh --show-args
```

检查项包括 30 Hz、50×58 动作、三阶段提示、cam0 头部、cam1 左腕、cam2 右腕以及本机 GELLO 配置。actor-test 使用本机真实基座、零 LoRA 和临时初始化的网络测试候选策略加载和 RTC，需预留显存。不会启动硬件或发布测试策略。

```bash
DUAL_LOCAL_GPU=0 bash scripts/dual.sh ui
```

打开 [独立 UI](http://127.0.0.1:8876/)，确认 Subtask 14999、Train RTC、每轮 8 步、Home、fast、录制开启、相机空闲。在「权重与代码 → 盖杯阶段 RL 权重」选择原版 14999 或本机 EXPO 快照，点击「启动推理」。服务只在本机 19769 端口推理。等待「盖杯实际加载」显示推理端确认的版本。原版可以在空闲时从另一终端运行以下命令，用模拟观测验证推理及 RTC 前缀。EXPO 需要指定对应的校验值，见下文。执行期间不要运行探测。

```bash
bash scripts/dual.sh probe
```

### 主相机启动验收

双臂工位启动硬件时，从 `SHARPA_CAMERA_CAM0_PARAMS` 指向的原配置生成本项目专用的 `.local/cam0-dual.yaml`，保留原文件。主相机同时开启 640×400、20 Hz 的 RGB 和深度流，关闭帧同步，启用自动曝光，曝光和增益均设为 -1，激光和 LDP 保持关闭。模型和录制仍只使用原来的三路 RGB。

包括 fast 在内的启动方式都会先检查三路相机身份和图像，再启动控制端和 Home。主相机需要连续 3 秒满足以下条件。

- 按图像时间戳和本机接收时间分别计算的帧率均在 18–22 Hz，至少 85% 的源帧间隔在 40–60 毫秒。
- 每帧横纵各每隔 8 个像素采样，平均亮度在 45–220 之间，亮度低于 25 的样本占比不超过 65%。亮度范围为 0–255，阈值按本工位光照设置。

从首帧开始给自动曝光留出 12 秒稳定时间，持续异常会阻止执行。无图像时仍受相机启动总超时限制。查看本回合 `hardware.log` 中的 `[camera-startup] 主相机验收通过` 或异常详情。若未通过，先排除遮挡、光照和相机连接问题，再重新启动执行。运行中不会自动重启相机。

### 左右腕相机启动恢复

| 相机 | 序列号 | 独立 USB 控制器 | 恢复成功标记 |
|---|---|---|---|
| 左腕 cam1 | `CV2C861000YY` | `0000:07:00.0` | `cam1_usb_reset` |
| 右腕 cam2 | `CV2A96100075` | `0000:06:00.0` | `cam2_usb_reset` |

启动执行时，程序在相机驱动启动前和启动验收期间检查两只腕相机的 USB 连接。若单侧掉线，先释放本次启动的相机驱动。持有相机锁、另一侧独立在线、控制端未启动、目标 PCI 拓扑与设备身份匹配且控制器下没有其他 USB 设备时，才可单独重置掉线侧。每次启动最多重置一次。双侧同时掉线、掉线侧发生变化或拓扑不符时停止启动。若设备仍在 USB 列表中，单纯的 ROS 无应答不会触发重置。

重置后最多等 45 秒识别指定序列号。即使选择 fast，也要重新核验三路序列号、实际帧率、主相机亮度、图像对齐和至少 30 秒的时钟稳定性。全部通过后才启动控制端。再次掉线、识别超时或验收失败时停止本次启动。查看本回合 `hardware.log` 中对应的相机编号和恢复标记。执行期间和只读检查不会触发重置。

本机已经安装两套专用服务，开机自动监听。仅限相同工位重装或更新时，由管理员在仓库根目录执行下列安装命令，按需选择对应侧。先核对 `dual/wrist_usb.py` 中的 PCI 路径和序列号、`scripts/wrist_usb/` 中的账户与本机一致。

```bash
sudo /bin/bash scripts/wrist_usb/install.sh cam1
sudo /bin/bash scripts/wrist_usb/install.sh cam2
systemctl status cup-lid-cam1.socket cup-lid-cam2.socket --no-pager
```

只有本机 `user` 和管理员可连接本地套接字。两侧分别使用管理员拥有的独立程序，不接收控制器编号或命令参数。停用左腕恢复可运行 `sudo systemctl disable --now cup-lid-cam1.socket`，右腕对应 `sudo systemctl disable --now cup-lid-cam2.socket`。停用后若对应腕相机缺失，启动会中止。控制器反复掉线时检查 USB 线、供电和扩展卡。

### 双手反馈检查

机器人空闲时可以只读检查 Wave SE 双手反馈。该命令只读取设备心跳和关节广播，不连接控制接口、不使能、不发送动作。

```bash
bash scripts/dual.sh sharpa-check --seconds 20
```

双臂 RL 工位的执行进程和检查命令限定使用 `eno1`。启动时核对本机 `hand_devices.json` 和环境中的左右序列号，按心跳确认设备类型、左右侧及反馈来源。左手 UDP 50000、右手 UDP 50010 的接收套接字在绑定前按 Wave SE 5.0.11 的报文长度、包头和对应手的完整序列号过滤。心跳 UDP 54321 也限定在 `eno1`。检查结果中的频率是原始关节广播频率，控制指令仍为 30 Hz。

首次使用或修改 `dual/sharpa_rx.c` 后会用本机 `cc` 在 `.local` 构建接收过滤库。加载仅作用于本项目的执行和检查进程。缺少网卡、身份不匹配、收不到有效反馈或 SDK 未绑定过滤套接字时禁止执行。请检查设备、网卡和序列号配置后复测。不要关闭校验或修改共享 SDK 来绕过检查。该检查不代表真机抓取验收。

### 接管与审核

执行空闲时运行 `bash scripts/dual.sh gello-check --seconds 30`，独占读取双侧 GELLO 主控臂的 7 个关节，输出总线帧率、读取失败次数、最大间隔和最新关节角。诊断不控制机械臂或设置主控臂力矩，退出后释放串口。若无法确认主控臂力矩已关闭，检查会中止。

RL 执行只采集右侧 GELLO 和右手 Manus 作为接管输入，双侧机器人反馈仍须有效。进入初始动作前，右侧 GELLO 需要连续 3 帧有效数据。启动准备期间允许在本机配置的等待时间内重新采样。进入初始动作后，总线超过本机 250 ms 限制会锁定故障，过期数据不能用于接管。

两台 PCsensor 踏板的型号和键码相同。按本机 `.local/pedals.json` 中的 `session` 和 `arms` 分配角色，两项分别写入对应的 `/dev/input/by-path/` 键盘路径。保留各自的 USB 口，换线或换口后先运行踏板诊断核对。诊断只读输入，不连接机械臂。按下左、右踏板时，回合踏板应显示 `A`、`C`，双臂踏板应显示 `arm_left`、`arm_right`。松开后再踩才会再次切换。原部署、遥操控制器及其他驱动不可同时写入机械臂或手。

```bash
bash scripts/dual.sh pedal
# Ctrl+C 退出踏板诊断
bash scripts/dual_glove.sh
```

手套脚本只启动 Manus 和 V4 映射。单关节越界不超过 0.05 rad 时，只限位该关节，保留其余关节和原始时间戳。更大偏差、非有限值、无效关节结构和过期数据仍被拒绝。

在 UI 启动执行会驱动硬件。Home 和初始过渡结束、RTC 开始后才处理踏板。启动时松开两套踏板。

| 踏板 | 左键 | 中键 | 右键 |
|---|---|---|---|
| 回合 | A 第一次暂停，第二次接管右手，右臂保持 | 结束录制，双臂双手回启动 Home，再失能 | C 从接管或保持恢复策略 |
| 双臂 | 左键不启用 | 结束录制，双臂双手回启动 Home，再失能 | 接管后踩一次开启右臂跟随，再踩一次保持 |

1. 踩一次回合踏板 A 后松开，暂停模型并保持最后一帧的双臂双手目标。等待期间移动 GELLO 或手套不会直接控制机器人。暂停期间仍计入回合的 120 秒。
2. 再踩一次 A，右臂默认保持，右手先从上一指令平滑对齐接管瞬间的实测关节位置，再用 0.6 秒逐步引入手套目标。每关节指令变化限制在 1 rad/s 以内，大幅度动作或接触物体时可能需要更久。对齐结束时，右手跟踪误差仍超过 0.15 rad 会停止执行。右侧接管输入未就绪时继续保持，恢复后需再踩 A。已经接管后输入过期仍会停止。
3. 接管期间左臂和左手保持模型暂停前的目标。接管右手后，单独踩一次双臂踏板右键，右臂才开始跟随 GELLO。提前踩住或与 A 同时踩下时，需松开后再踩。再踩一次右键，右臂保持当前目标，右手继续跟随手套。每次用回合踏板 A 暂停并重新接管后，都要单独开启右臂跟随。踩回合踏板 C 从保持或接管恢复双侧模型控制。

人工接管时，右臂按各关节的上一帧指令和最新实测角度限制目标超前量。偏差达到 0.025 rad 后，继续增大偏差的动作逐渐减速。达到 0.040 rad 后停止向该方向推进，减小偏差的动作仍按原速度上限执行。受限期间未执行的 GELLO 位移会丢弃，反馈恢复后不会集中补走。重新启用右臂跟随会从当前目标重新建立相对映射。实测跟踪误差超过 0.050 rad 时仍触发原有保护。控制日志 `control.jsonl` 的 `right_arm_limited_joints` 按帧记录受限关节编号（1–7）。

踏板不承担急停功能。RTC 运行满 120 秒也会结束。UI 取消或异常中断的回合不进入训练。

**两套踏板的中键都会触发实机运动。** 在 RTC 执行期间，策略、接管或保持状态下都能触发。系统停止当前策略，关闭录制并收到确认后，复用本轮启动时已通过验收的双臂双手 Home 目标、速度和验收配置。回程动作不进入训练。同时或重复踩中键只请求一次回程。120 秒超时、UI 取消和异常中止不会自动回 Home。正常结束时 SDK 通过关闭输入管道正常退出，并保留独立双手失能读回报告。缺少任意一侧确认时本轮不核验、不入库。

采集前在机器人电脑的交互终端启动一次连续核验，保持窗口打开。

```bash
bash scripts/dual.sh review-loop
```

窗口只自动处理启动后在 `.local/episodes/<日期>/<本次执行目录>` 完成的回合。录制和失能报告通过后，核验窗口先询问是否保留。输入 `1` 回车保留并进入 JEV 核验，输入 `2` 回车丢弃。选择保存在回合目录的 `review_choice.json`。丢弃的回合不向 JEV 发送图像、不进入训练、不计入十轮。

新回合在保留菜单选择 `2` 后，核验端与部署 UI 会在人工选择和视频导出都完成时自动清理。导出进程必须正常退出，且 `ffprobe` 确认头部、左右腕、三视角合成四个 MP4 的帧数和视频包数均符合导出报告。通过后只删除该回合的 `rosbag/rosbag_0.db3`，保留视频、日志、选择记录和元数据。清理结果见回合目录的 `raw_cleanup.log`，导出结果见 `video_export.json`。视频缺失、校验失败、回合已入库或导出异常时保留原始录制。此规则不追溯旧回合。选择保留后，在 JEV 评分菜单改判或跳过都不会触发清理。

仅在盖杯子阶段使用在线 RL。若采集只做盖杯，完成后可踩任一踏板中键结束并回 Home。若继续执行，盖杯结束时切换到摇茶子任务。回放按控制日志中的提示截取开头连续的盖杯帧，遇到其他提示即停止，之后切回盖杯也不会拼接。未切换提示时，以本轮正常结束为边界。选择保留时原始录制覆盖完整回合。

JEV 只评估盖杯末段。它优先判断左腕近景里大盖和小帽是否都已就位。无需松手、摇茶、放杯或归位。即使后续摇茶失败，也按盖杯结果打分。图像无法验证气密性。阶段内掉盖、洒漏等事故由操作员复核，后续阶段发生的事故不扣分。奖励只写入盖杯阶段最后一个有效动作，不累加。

有建议时按 `1` 采纳、`2` 改判、`0` 跳过，输入后按回车。改判后同一窗口列出下表。没有配置密钥、最高概率低于 0.80、返回不确定或接口异常时直接进入人工菜单。核验完自动等待下一轮，Ctrl+C 退出。

| 人工菜单 | 结果 | 终局奖励 | 判定条件 |
|---:|---|---:|---|
| 1 | `success` | +1.00 | 大盖和小帽均已盖紧 |
| 2 | `large_only` | +0.25 | 大盖已就位，小帽未盖好 |
| 3 | `failure` | −0.25 | 大盖未盖好 |
| 4 | `drop` | −0.65 | 盖杯时掉盖或松脱 |
| 5 | `spill` | −1.00 | 盖杯时洒漏、杯倒或掉杯 |

本机可用环境变量 `OPENROUTER_API_KEY` 或私有文件 `.local/jev.key`。启用密钥后，连续核验和单轮 `jev` 核验会向 OpenRouter Decisions 的 `typesafe/jev-1.14` 发送盖杯阶段末帧三路图像和稍早的一张左腕图，共 4 张 JPEG。发送尺寸 280×280，训练仍使用 224×224。未确认的回合不入库。

```bash
# 补审旧回合时，使用 UI 中的实际输出目录
EPISODE=".local/episodes/<日期>/<本次执行目录>"
bash scripts/dual.sh review "$EPISODE" jev
```

补审单轮同样使用数字菜单。可保留原始记录并选择 0 跳过。只有盖杯阶段自主成功的回合进入在线 VLA 成功池。本机新回放存入 `.local/accepted_lid`。旧版全程奖励、训练恢复点和候选权重与新版不兼容。

审核后终端显示本机累计保留的轮数和批次进度。丢弃和中止的回合不计数。前 9 个有效回合可以连续采集，凑齐 10 个后按下节同步一次。训练以服务器收到的未处理回合数为准。本机计数不代表上传或训练完成。双臂版采集端不等待远程更新，可以沿用当前策略采集下一批。

### 按轮次查找采集包

连续核验和单轮补审都在成功入库后分配本机累计轮次。每 10 轮为一批，按入库顺序跨天累计。保留并核验的失败回合也计数。丢弃、跳过、异常中止或重复核验都不会新增编号。批号表示本机采集进度，远端训练进度以服务器日志为准。

在 `.local/按轮次/采集包/` 打开原始回合目录，在 `.local/按轮次/训练包/` 打开同名 NPZ。例如 `第0052轮_第006批第02条_2026-12-24_10.44_盖盖子摇茶 Subtask_step-14999_原版14999` 对应本机第 52 轮。最后一段取自当轮推理服务返回的盖杯版本。两处使用相对符号链接，原始录制目录和训练端使用的哈希文件名保持不变。单独复制到其他电脑时应复制链接指向的实际内容。

首次运行按已有 NPZ 的写入时间补齐旧数据，之后按 `.local/按轮次/编号.json` 保持编号。请保留该文件。核验终端启动时自动补齐，也可从项目根目录手动运行以下命令，不会触发核验或上传。

```bash
bash scripts/dual.sh rounds
```

### 29 服务器四卡 EXPO-FT

本机脚本读取忽略提交的 `.local/remote.env`，其中 RL_HOST 是 SSH 别名 29，RL_DIR 是专用工作目录。首次部署时另需 `.local/server.env`，包含训练机上的 EXPO_PYTHON、EXPO_SITE 和 EXPO_EXPERT_ROOT，分别指向已有的 Python 3.11、包含 PyTorch 和 CUDA 库的 site-packages、双臂示范集 shaketea-subtask 目录。训练机需要 uv 和 CUDA 12.8。已部署的环境无需重复初始化。

```bash
# 本机初次同步，校验本机和远端的基座副本
bash scripts/dual.sh bundle
bash scripts/dual.sh upload
source .local/remote.env
ssh 29 "cd $RL_DIR && bash scripts/dual_server.sh setup"
ssh 29 "cd $RL_DIR && bash scripts/dual_server.sh inspect"
ssh 29 "cd $RL_DIR && bash scripts/dual_server.sh smoke"
```

训练只使用 0、1、2、3 号卡。inspect 根据 14999 训练记录中的向量映射校验 A/B 两组示范的 116 维原始状态、58 维目标、三路 RGB 和阶段，按原始采集时间及记录 ID 取最新 20 条。现场已确认 A/B 均为成功示范，当前 20 条的 ID 已固定在 `work/confirmed-experts.json`。首次建库时可用以下命令固定，续训期间不要替换。smoke 仅用隔离样本测试更新和临时导出，正式回放和候选策略不会混入测试数据。

```bash
source .local/remote.env
ssh 29 "cd $RL_DIR && cp -n work/candidate-experts.json work/confirmed-experts.json"
# 日志中 Ready 表示专家池准备完成，已有服务时无需重复启动
ssh 29 "cd $RL_DIR && tail -n 10 work/learner.log"
# 仅在需要重新启动时运行，前台日志也写入同一文件
ssh 29 "cd $RL_DIR && bash scripts/dual_server.sh learner 2>&1 | tee -a work/learner.log"
```

训练使用上游 `EXPOLearner`、`PiReplayBuffer`、`BatchProcessor` 和 `EpisodeUpdateSchedule`，由双臂适配层读取审核回合。基座的状态和动作归一化、双臂相对初始测量位置的增量、双手绝对角度以及 0–10 步训练前缀来自 14999。VLA 使用原仓库的冻结规则，更新视觉及动作投影等可训练层和 PaliGemma、动作专家的 LoRA，保留大语言模型中被冻结的基座参数。

与上游长期打开的 RPC 连接不同，本机和训练机通过显式同步交换回合与候选权重。review 按本机 ROS 时间将三路最近且不晚于指令的 RGB 对齐到 30 Hz 控制记录，超过 200 毫秒的观测会被拒绝。NPZ 包含 224×224 JPEG、关节实测、任务阶段、下发目标、时间、控制来源、策略版本与回报。原始视频、ROS 包和硬件配置留在本机。以下命令会传送所有审核保留的 NPZ，包含现场图像，确认可传输后使用。

```bash
bash scripts/dual.sh push-reviewed
```

启动后先解码专家示范，首批 10 个审核回合到齐后才加载四卡模型。随后每收到 10 个新回合触发 20 次 learner 更新。每次执行 20 次 critic 更新、1 次编辑器及温度更新。VLA 每批使用 16 个专家窗口和 48 个在线自主成功窗口，缺少符合条件的在线样本时跳过该次 VLA 和 LoRA 更新。盖杯期间接管的片段可训练 critic 和编辑器，整个盖杯段排除出自主成功监督。之后的接管不影响盖杯资格。保持、等待恢复和结束帧不作为动作标签。专家示范只从开头连续的盖杯阶段采样 50 步窗口，不跨阶段，也不进入 RL 回放。最近 10 万步用于回放，每批保存恢复点，每 20 个回合保留长期检查点。恢复依赖原有的 `work/accepted`、专家清单与检查点。

### 候选策略切换和回滚

训练日志的 Published 行给出文件名、SHA-256 和 VLA 步数。快照含 VLA 可训练参数、LoRA、视觉编码器、编辑器和目标 critic。本机仍从本机 14999 加载冻结参数，使用 8 个原始候选和 8 个编辑候选，保留已承诺的 RTC 前缀。本机只对盖杯提示启用候选策略。摇茶与放杯归位使用本机 14999 原始参数，关闭 LoRA 增量、编辑器和 critic 选择，仍保留已承诺的 RTC 前缀。下载新版本不会切换推理中的权重。

```bash
export RL_POLICY=expo-50.safetensors RL_SHA256='<训练日志中对应的 64 位 SHA-256>'
bash scripts/dual.sh fetch-policy
```

1. 打开在线 RL UI。空闲时每 15 秒扫描一次 `.local/policies/`，也可以点「刷新列表」。支持下载脚本生成的校验值文件名和 `expo-<版本号>.safetensors`。列表按文件内的版本号排列，同版本可用校验值前缀区分。残缺、格式不符或不兼容的文件会被跳过。模型加载时再次核对完整 SHA-256。
2. 确认上个回合已结束并完成失能。在「盖杯阶段 RL 权重」中选择版本，点击「启动推理」。UI 管理的模型会在需要时重载，无需重启 UI。外部终端启动的推理服务需先在原终端停止。页面会记住上次提交的选择，启动 UI 时显式设置 `DUAL_POLICY` 可预选对应校验值。所选文件缺失时须重新选择。
3. 「盖杯实际加载」来自推理端握手，鼠标悬停可查看完整校验值。核实版本后在空闲时验证模拟观测，再点「核对执行配置」。更换权重会使旧核对失效，执行和清理期间禁止切换。回滚时选择「原版 14999（关闭 RL）」，重新启动推理并核对。

```bash
# EXPO 使用该文件对应的完整 SHA-256
DUAL_POLICY="$RL_SHA256" bash scripts/dual.sh probe
# 原版 14999
DUAL_POLICY=base bash scripts/dual.sh probe
```

## 上游单臂部署

## 运行关系与前提

机器人电脑运行 Franka/Sharpa/相机驱动、手套输入、本地 GPU actor 和接管客户端；训练服务器运行 learner。机器人实时观测、推理和轨迹接续在本机，完整回合上传、训练和策略同步经 SSH 隧道完成。

当前已用配置为 Linux x86_64、机器人 RTX 5090、服务器 4 张 RTX PRO 5000 72GB。机器人 Pixi 环境要求驱动报告 CUDA ≥12.9 和 glibc ≥2.34，先用 `nvidia-smi` 确认驱动工作。模型锁文件使用 Python 3.11、JAX 0.5.3、Torch 2.7.1；Blackwell 入口另外加载 cuDNN 9.8.0.87、NCCL 2.28.9 和 CUDA 12.8 系统库。

在两台电脑安装 Git、SSH、uv 和 Pixi，clone 同一仓库。不需要初始化子模块：本链路的 OpenPI、机器人 ROS 源码、GELLO 输入为普通文件。

```bash
git clone git@github.com:orange0131/cup_lid_RL.git
cd cup_lid_RL
```

## 单独准备的资源

| 资源 | 要求 |
| --- | --- |
| `cup_franka_10000/` | 完整保留 `params/`、`assets/`、`deployment_identity.json` 等 checkpoint 身份文件，不能只复制参数目录 |
| `initialization.npz` | 既有真实观测初始化文件；两路 RGB、58 维状态及 checkpoint 身份应匹配；只用来构造形状，不注入 RL replay |
| 专家 A/B 数据 | 已确认成功的 `A/1124_30_250_normal`、`B/1124_26_251_normal`；保留 LeRobot 元数据、Parquet 和视频的目录结构 |
| Manus + V4 | 有权限安装的 SDK、已构建 V4 工作区和 `retarget-v4` Pixi 环境；`Calibration_left.mcal` 标定须单独复制或按新设备重新校准 |
| Jev key | 在机器人端 `li-agent-mono/.env` 设置 `OPENROUTER_API_KEY`，模板见根目录 `.env.example` |

原机器资源位置：本地 checkpoint 为 `/home/litchi/expo-ft/cup_franka_10000`，初始化文件为原机器人仓库 `.deploy/sharpa-rl-validation-20261202/initialization.npz`。29 的 checkpoint 为原模型仓库 `.deploy/checkpoints/cup_franka_10000`，初始化文件为 `.deploy/sharpa-rl-preflight-20261202/initialization.npz`，专家根目录为 `/mnt/data/train_platform/datasets/cup_sharpa/normal/cup_lids_left/`。

例如从现有 29 复制初始化文件到新电脑的忽略目录；权重和专家数据采用同样的 `rsync -a` 方式单独复制：

```bash
mkdir -p assets
rsync -av 29:/mnt/data/users/zhaohuan/workspace/code/expo-ft/.deploy/sharpa-rl-preflight-20261202/initialization.npz assets/
```

原手套工作区位于 `/home/litchi/cup_sharpa/Franka_Gello_Sharpa_armhand/portable_deps/litchi_hardware`。其 V4 目录的 `LICENSE.vendor` 明确禁止上传到公开或共享仓库；由具有相应权限的用户单独在目标设备准备。`workspace` 参数要求该目录具有 `ros2/src/manus_sharpa_teleop`、`ros2/install/manus_sharpa_teleop`、`ros2/install/sharpa_wave_description` 和 `.pixi/envs/retarget-v4/bin/python`。

## 安装环境

机器人端，从本仓库根目录执行：

```bash
bash scripts/setup_model.sh
cd li-agent-mono
pixi install --locked -e expo-ft
pixi run --locked -e expo-ft expo-ros-build
pixi run --locked -e expo-ft expo-hardware-check
cd ..
```

上述 `expo-ft` Pixi 环境从已有 `pypi.litchibot.top` 包源获取 `inspect-robots`、`litchi-hardware[manus,sharpa]` 等依赖，需要相应网络/权限。安装失败时保留报错，不用别的环境替换已锁定依赖。Manus 重定向工作区是额外环境，按其供应方提供的构建说明准备。

训练服务器只需模型环境，无需 ROS：

```bash
bash scripts/setup_model.sh
```

模型安装脚本使用仓库内 `uv.lock`，把匹配的 cuDNN/NCCL 放到模型仓库 `.deploy/`；系统仍需 CUDA 12.8 的 `libcublasLt.so.12`、`libcublas.so.12`、`libcudart.so.12` 和 `libnvrtc.so.12`。默认路径 `/usr/local/cuda-12.8/lib64`，其他安装位置在启动前 `export EXPO_CUDA_LIB_DIR=/实际路径/lib64`。入口会检查文件是否存在。

## 生成本机配置

两台电脑分别执行，参数填写各自真实路径。服务器不使用手套配置，仍可生成该字段占位：

```bash
python3 scripts/configure_machine.py \
  --checkpoint "$PWD/assets/cup_franka_10000" \
  --initialization "$PWD/assets/initialization.npz" \
  --expert-a "$PWD/datasets/cup_lids_left/A/1124_30_250_normal" \
  --expert-b "$PWD/datasets/cup_lids_left/B/1124_26_251_normal" \
  --glove-workspace "$HOME/cup-lid-glove/litchi_hardware" \
  --glove-calibration "$HOME/cup-lid-glove/litchi_hardware/calibration/metaglove" \
  --learner-host 29
```

生成 `.local/environment.sh`、`.local/client.rl.json`、`.local/gello.json`、`.local/manus.json`。生成器只改资源路径，不改变动作维度、模型 prompt、限位、控制周期或 Home。GELLO 输入直接使用本仓库 `third_party/gello_input`，不再依赖原机器另一个遥操仓库。

启动前核对 `li-agent-mono/data/robots/franka_single_sharpa.real.yaml` 中机器人 IP、相机/手设备身份，核对 `gello.ftb8hjz1.yaml` 的串口和映射。当前 Sharpa serial 为 `C5549534C555`，GELLO serial 为 `FTB8HJZ1`，手套 dongle 为 `A59A49C6`；换成不同设备时配置应匹配实物。`run.sh hand` 的 serial 可以在额外 ROS 参数中覆盖。

既定 Home（rad）为 `[0.077267677, 0.638628066, -0.579041183, -1.976946950, 0.110427767, 2.317985058, 1.204886079]`。

## 启动顺序

在独立终端、各自仓库根目录执行。已有工位和驱动直接复用。

机器人终端 1～3：

```bash
bash scripts/run.sh hardware
```

```bash
bash scripts/run.sh hand
```

```bash
bash scripts/run.sh glove
```

手套输入发布计数应递增，话题为 `/teleop/sharpa/left/target`。GELLO 和踏板由 rollout 客户端读取，无需另起臂遥操程序。

训练服务器终端：

```bash
export CUDA_VISIBLE_DEVICES=3,4,5,6
export EXPO_RUN_NAME="sharpa29_batch10_$(date +%Y%m%d_%H%M%S)"
bash scripts/run.sh learner \
  --collection_episodes_per_batch=10 --updates_per_batch=20 \
  --transitions_per_update=0 --checkpoint_interval=0 \
  --checkpoint_episode_interval=20 --max_steps=60000
```

机器人电脑再开启隧道和本地 actor：

```bash
bash scripts/run.sh tunnel
```

```bash
export EXPO_LOCAL_GPU=0
bash scripts/run.sh actor
```

等待 `LOCAL_ACTOR_POLICY_READY` 和 `EnvClient listening for rollout client on 127.0.0.1:8102`，再开始机器人客户端：

```bash
bash scripts/run.sh rollout
```

端口对应：29 learner `127.0.0.1:8102` → SSH 本机 `127.0.0.1:18102` → 本机 actor；机器人客户端连接本机 actor 的 `ws://127.0.0.1:8102`。

## 操作与保存

机器人停止时按提示准备场景，Enter 开始回合；`h + Enter` 回 Home，`q + Enter` 退出。A 踏板切换接管/保持，B 结束回合，C 恢复策略。手套控制 Sharpa，GELLO 控机械臂。120 秒回合包含人工接管和保持时间。

混合回合先选择保留或丢弃；评分后人工确认成功、失败或杯子倾倒。成功标准是“大盖放在右侧透明杯上，小帽封顶部”。Jev 自动视觉评分尚未完成独立校准，阶段分关闭，保留人工终局复核。

每 10 个有效回合执行 20 次 learner 更新，期间暂停采集。第 20、40、60…个有效回合保存模型，replay 与日志每轮落盘。`max_steps=60000` 是累计数据步数上限；完整 120 秒回合约 3600 步，总步数用完时会正常结束并存最终 checkpoint。需要更长采集计划时显式调整该参数。

更换采集批次大小或专家池后新建 run，不能直接按新调度恢复旧 run。异常中止和主动丢弃回合不进入 replay、不计数。停止确认后程序回到人工准备；未确认时保持等待处理。

独立 GELLO + 手套遥操可用 `bash scripts/run.sh teleop`，只回机械臂可用 `bash scripts/run.sh home`。这两条会实际驱动设备，在明确需要时执行。关闭时依次退出 rollout 并确认停止，再退出 actor、learner、隧道、手套输入和工位驱动。

## 软件核验

以下不连接机器人，不证明真机运行结果：

```bash
cd expo-ft
CUDA_VISIBLE_DEVICES='' JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest tests/test_update_schedule.py tests/test_batch_collection.py \
  tests/test_episode_checkpoints.py tests/test_checkpoint_requests.py \
  tests/test_deferred_rewards.py tests/test_rtc_discard.py -q
```

原仓库完整说明仍位于 `li-agent-mono/docs/quickstart/pi05-single-franka.md`；其中历史绝对路径属于原部署，当前新电脑优先使用本页根目录入口。
