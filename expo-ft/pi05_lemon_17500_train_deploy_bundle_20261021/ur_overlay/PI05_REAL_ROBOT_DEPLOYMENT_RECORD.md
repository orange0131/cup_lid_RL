# π0.5 Lemon 真机部署记录

更新时间：2026-10-14
项目：`Scoop the lemon slice into the cup while the left hand supports it.`

这份文档记录策略服务、阶段 agent、真实机器人执行和 shadow 测试。目录存在只能证明程序曾经写入记录，不能证明整次任务成功完成；没有完整日志或明确结果的条目统一标记为“待核实”。

最新进展：2026-10-14，用户明确反馈 Haomin `17500` 铲柠檬入杯真机部署成功，详情见第 11 节；与第一次全量微调的对比见第 12 节。历史条目保留当时结论。

## 1. 固定部署条件

### 硬件

- 双 UR 机械臂，每臂 6 个关节。
- 双 O30 灵巧手。任务中左手和右手通常由固定姿态/保持逻辑控制，不由 π0.5 输出手部动作。
- 三路 RGB：`cam0`（头部）、`cam1`（左腕）、`cam2`（右腕）。对应话题分别为 `/cam0/color/image_raw`、`/cam1/color/image_raw`、`/cam2/color/image_raw`。
- UR 状态：`/left/joint_states`、`/right/joint_states`。
- 部署使用的动作通常是双臂 12 维绝对关节目标，单位为 rad。

右腕相机在历史上曾被大幅调整，之后恢复到原安装方式。当前默认部署配置包含 `cam2`，不应在没有重新确认配置和训练图像语义的情况下屏蔽右腕相机。

### 阶段 agent

自动阶段部署加载独立的六状态 agent，不属于 π0.5 LoRA checkpoint：

```text
/home/descfly/Convert_data/outputs/lemon_phase_agent_v3_189/model.pt
```

状态含义：

| 状态 | 含义 |
|---:|---|
| 0 | 初始接近并建立左手支撑 |
| 1 | 对准铲子 |
| 2 | 铲取柠檬 |
| 3 | 抬起并移动到杯子上方 |
| 4 | 倒入杯中 |
| 5 | 完成 |

阶段切换按 `0→1→2→3→4→5` 顺序进行，并经过平滑、阈值、最短驻留时间和持续确认。  
`--auto-phases` 表示由 agent 自动判断；`--shadow` 只观察、推理和记录，不向机器人发送动作；`--execute` 才会真实执行。

## 2. Checkpoint 清单

| 名称 | 训练来源/用途 | 父权重与数据 | 已知路径 | 对应部署配置 | 当前状态 |
|---|---|---|---|---|---|
| 官方 π0.5 base | 新相机数据 LoRA 初始化 | 官方预训练权重 | 032：`/mnt/local_data/mengjie_he/pi05_phase214/shared/openpi-assets/checkpoints/pi05_base/params`；本机临时副本：`/tmp/pi05_base_from_032` | 无直接策略部署记录 | 已上传/用于训练；真机结果未知 |
| `2250` | 旧 Lemon LoRA，曾用于人工/自动阶段实验 | 旧相机视角数据 | `/home/descfly/Downloads/lemon_pi05_2250_deploy_bundle/checkpoint/2250` | `robot_control/config/lemon_pi05_2250_auto_phase_deploy.yaml` | 有旧部署链路；完整成功率未形成正式报告 |
| `new65_from33000/9000` | 旧相机视角数据训练 | `new65_from33000` 训练任务 | `/home/descfly/Convert_data/outputs/checkpoints/pi05_lemon_lora_new65_from33000/lemon_new65_from33000_20260926/9000` | `robot_control/config/lemon_pi05_new65_9000_auto_phase_deploy.yaml` | 曾做真机部署；总体方向较好，但铲子与案板平行度不足，铲取失败/不稳定；后续出现局部小幅波动和抽搐 |
| `phase214_base_30k/29000` | 032 上 214 条数据训练 | 214 条带阶段标注数据 | 服务器：`/mnt/local_data/mengjie_he/pi05_phase214/runs/phase214_base_30k/results/pi05_lemon_phase214_base_lora/phase214_base_30k/29000`；本机：`/home/descfly/Downloads/server032_models/phase214/29000` | `robot_control/config/lemon_pi05_phase214_29000_auto_phase_deploy.yaml` | 曾尝试 shadow/自动部署；出现 checkpoint 与服务配置不匹配，未确认成功执行 |
| `phase147_from9000/6000` | 从 `new65_from33000/9000` 用带五时间戳数据继续微调 | 99+48 条高质量阶段数据；父权重为 `new65_from33000/9000` | 服务器：`/mnt/local_data/mengjie_he/pi05_phase214/runs/phase147_from9000/results/pi05_lemon_phase147_from9000/phase147_from9000_6000/6000`；本机：`/home/descfly/Downloads/server032_models/phase147_from9000/6000` | `robot_control/config/lemon_pi05_phase147_auto_phase_deploy.yaml` | 已下载；有 online/shadow 记录目录；完整真机结果待核实 |
| `phase202_plus48/30000` | 202 条/202+48 数据实验的服务器 checkpoint | 阶段数据训练任务 | `/home/descfly/Downloads/server032_models/phase202_plus48/30000`（以本机实际目录为准） | 未确认对应正式部署配置 | 尚未找到明确真机部署结果 |
| `lemon_wrist_reset_base_lora_50k` | 新腕部相机视角数据 LoRA | 官方 π0.5 base；约 200 条新视角、阶段标注数据 | `/home/descfly/hmj/pi05_wrist_reset_local/results/pi05_lemon_wrist_reset_base_lora/lemon_wrist_reset_base_lora_50k` | 尚未建立正式部署配置 | 尚未真机部署；曾准备从 `14500` 恢复到更长训练 |
| `lemon_wrist_reset_phase_hold_50k/29500` | 新腕部相机视角、双臂阶段保持训练 | `new65_from33000/9000` 父权重；209 条有效新视角数据；state0 保持右臂，state1–4 保持左臂 | `/home/descfly/hmj/pi05_wrist_reset_local/results/pi05_lemon_wrist_reset_phase_hold/lemon_wrist_reset_phase_hold_50k/29500` | `robot_control/config/lemon_pi05_wrist_reset_29500_deploy.yaml` | 已进行真机测试；定位粗略正确，精定位、接触安全和铲面姿态失败；由操作者中止 |
| `lemon_wrist_reset_single_prompt_50k/50000` | 新腕部相机视角、单一 prompt 训练 | 官方 π0.5 base；新腕部相机数据 | `/home/descfly/Downloads/pi05_wrist_reset_single_prompt_50k_deploy/50000` | `robot_control/config/lemon_pi05_wrist_reset_50000_single_prompt.yaml` | 2026-10-12 真机测试失败；用户报告左手直接触碰桌面，动作极不安全；禁止继续使用 |

### 已知指标

`phase147_from9000/6000` 的状态输出记录为：

```text
latest_saved_step: 6000
best_three: 6000, 5000, 4000
val_loss:
  4000: 0.012243025004863739
  5000: 0.011990190483629704
  6000: 0.011797213926911354
step 6000 val_trajectory_cosine_similarity: 0.9515664577484131
completed_steps: 6000 / 6000
```

这些是离线训练指标，不等价于真机成功率。

新腕部相机训练目录中曾见到的 checkpoint：`8500 9000 9500 11000 12000 12500 13000 13500 14000 14500`。

指标文件：

```text
/home/descfly/hmj/pi05_wrist_reset_local/results/pi05_lemon_wrist_reset_base_lora/lemon_wrist_reset_base_lora_50k/metrics.jsonl
```

## 3. Checkpoint 校验信息

部署配置内已记录的动作 checkpoint SHA-256：

| 配置 | SHA-256 |
|---|---|
| `lemon_pi05_2250_auto_phase_deploy.yaml` | `9c29ec4afd7d17aef638f616850fbf306c0a1122ed12bda5f212716177dad5be` |
| `lemon_pi05_new65_9000_auto_phase_deploy.yaml` | `86229597f823c09fdcd16f14f7f2d30d3848af661fb2cdc47912afeff740087a` |
| `lemon_pi05_phase147_auto_phase_deploy.yaml` | `1371ce4ab42918d6002bad1c1465b9392be49614c2aa0e513f96dcf8acabba0e` |
| `lemon_pi05_phase214_29000_auto_phase_deploy.yaml` | `dac8eee5c3bb219be5e4bbb4dd4c9a03c4751465b6d65ae41f836f97ee71723a` |
| `lemon_pi05_wrist_reset_50000_single_prompt.yaml` | `405a8fa3b6a43d30a63da0ada83ea6e5bfd7b3c025fdc858791b4b93a0f985cb` |

实际部署前应以完整 checkpoint 目录重新计算并核对：

```bash
find <checkpoint> -type f -print0 \
  | sort -z \
  | xargs -0 sha256sum > <checkpoint>.sha256
```

服务端的 checkpoint 元数据必须与部署配置的 `expected_policy_checkpoint_sha256` 一致。曾经发生过服务启动了一个 checkpoint、客户端却使用另一份配置的情况，客户端因此报错：`自动部署配置与实际动作checkpoint不匹配；请启动指定的2250服务`。这类错误应通过更正服务端 `--config`、`--checkpoint` 和客户端 YAML 的组合解决，不能绕过校验。

## 4. 已知部署记录

### `new65_from33000/9000`

- 曾进行真实推理和真机部署。
- 观察到整体动作方向较好。
- 右手铲子没有尽量保持与案板平行，导致铲取动作失败或不稳定。
- 后续观察到机械臂在局部位置反复小幅调整，表现为“抽搐”或局部波动。
- 曾计划记录策略推理输出关节角和机器人实际关节角，用于分析动作限幅、轨迹跟踪和服务端输出差异。
- 相关目录：`/home/descfly/Convert_data/online_new65_9000`、`/home/descfly/Convert_data/shadow_new65_9000`。

这些目录包含 `phase_session.json`、`phase_events.jsonl`、`collection_state.json` 等记录，但目录本身不能证明整次任务成功完成。

### `phase147_from9000/6000`

- 训练父权重是 `new65_from33000/9000`，数据是带五个时间戳的阶段数据微调结果。
- 已下载本机并建立对应部署配置。
- 相关目录：`/home/descfly/Convert_data/online_phase147_6000`、`/home/descfly/Convert_data/online_phase147_6000_20261008_111543`、`/home/descfly/Convert_data/shadow_phase147_6000`。
- 当前没有足够证据把这些记录写成“完整任务成功”；状态保留为“已尝试/待核实”。

### `phase214_base_30k/29000`

- 服务器 032 上训练的 214 条数据 checkpoint。
- 曾使用对应配置做 shadow/自动阶段部署尝试。
- 曾出现策略服务 checkpoint 与客户端部署配置不匹配。
- 相关目录：`/home/descfly/Convert_data/online_phase214_29000`、`/home/descfly/Convert_data/shadow_phase214_29000`、`/home/descfly/Convert_data/online_phase_supervision_phase214_29000`。
- 未确认完成完整真实任务。

### `lemon_wrist_reset_phase_hold_50k/29500`（2026-10-11）

- 推理 checkpoint：`/home/descfly/hmj/pi05_wrist_reset_local/results/pi05_lemon_wrist_reset_phase_hold/lemon_wrist_reset_phase_hold_50k/29500`。
- 训练起点：`new65_from33000/9000`；数据为新双腕部相机视角数据；训练目标加入阶段保持规则。
- 离线指标：`val_loss=0.0156671237`，`val_trajectory_cosine_similarity=0.9225268364`，综合 score `0.0168809054`。
- 部署模式：手动阶段切换，使用 `--all-phases`；未启用自动阶段 agent。
- 真实记录目录：`/home/descfly/Convert_data/online_wrist_reset_29500`。
- 影子记录目录：`/home/descfly/Convert_data/shadow_wrist_reset_29500`。
- 结果：操作者中止，判定为失败；不能进入下一轮完整任务验证。

现场表现：

1. 左手能够大致朝柠檬片进行粗定位，但精定位误差明显；下手没有可靠的轻接触行为，继续执行有压伤手指的风险。
2. 右手有接近柠檬片的趋势，但不能完成对齐。
3. 铲面与桌面夹角过大，铲子无法沿桌面进入柠檬片；下压力偏大，出现明显桌面干涉。
4. 整体效果明显差于父权重 `new65_from33000/9000`。

这次失败不是阶段切换错误。手动按回车后模型仍然输出了错误的精定位和接触姿态，因此问题在动作策略、视觉/工具几何适配和接触安全约束。

### `lemon_wrist_reset_single_prompt_50k/50000`（2026-10-12）

- 推理 checkpoint：`/home/descfly/Downloads/pi05_wrist_reset_single_prompt_50k_deploy/50000`。
- 部署配置：`robot_control/config/lemon_pi05_wrist_reset_50000_single_prompt.yaml`。
- 终端记录的启动模式：`--shadow`；未记录 `--execute` 或 `RUN` 确认。
- 结果：用户现场报告“左手直接触碰桌子”，动作幅度和接触风险都不可接受；本次判定为失败，禁止继续用该 checkpoint 做真机动作测试。
- 后续处理：保留服务器归档和 checkpoint，停止本机真机部署；重新部署前必须先完成离线回放、关节/末端轨迹检查和更严格的接触安全限幅。

注意：按程序约定，`--shadow` 应只观察和推理、不向机器人发送动作。若本次现场确实发生了机械运动，应另外核对是否同时存在 `--execute` 实例、旧控制进程或其他 ROS 动作发布者，不能仅归因于 shadow 策略输出。

### `2250` 与阶段 agent

- `2250` 是旧动作策略，六状态 agent 是独立模型。
- 自动模式仍属于实验性组合，旧动作策略的阶段 prompt 和新版 agent 的边界并非天然完全一致。
- 已有离线回放显示存在提前切换和漏切；这不是机器人成功率，也不能替代真机验证。
- 相关目录：`/home/descfly/Convert_data/online_phase_supervision`。

## 5. 已知异常

### UR 状态话题缺失

曾出现：

```text
等待 UR 关节状态超时：未收到 /left/joint_states
等待 UR 关节状态超时：未收到 /right/joint_states
```

检查：

```bash
ros2 topic list | grep -E 'left/joint_states|right/joint_states'
ros2 topic echo --once /left/joint_states
ros2 topic echo --once /right/joint_states
```

O30 可以初始化成功，但真实运动仍要求 UR Remote/ROS 状态正常。

### 右腕相机话题缺失

曾检查到 `/cam2/color/image_raw` 没有发布。三路检查：

```bash
ros2 topic list | grep -E 'cam0|cam1|cam2'
ros2 topic hz /cam0/color/image_raw
ros2 topic hz /cam1/color/image_raw
ros2 topic hz /cam2/color/image_raw
```

### O30 初始化与驱动退出

O30 初始化成功不代表 UR 运动链路成功。若启动时出现 ROS context 失效、关节状态超时或急停/驱动异常，应停止执行并记录原因，不把该次记录标成策略失败。

## 6. 当前部署命令

### 启动策略服务

在 `/home/descfly/hmj/pi05`：

```bash
JAX_PLATFORMS=cuda HF_HUB_OFFLINE=1 ./.venv/bin/python \
  scripts/serve_lemon_policy.py \
  --config <策略配置名> \
  --checkpoint <checkpoint完整路径> \
  --port 8001
```

### shadow

在 `/home/descfly/hmj/ur`：

```bash
source ./setup_env.sh
./.venv/bin/python tools/deploy_lemon_pi05.py \
  --config robot_control/config/<对应部署配置>.yaml \
  --auto-phases \
  --shadow \
  --record-dir /home/descfly/Convert_data/shadow_<实验名>
```

### execute

确认工作区无人、急停可用、遥操已停止、机器人起始姿态正确后：

```bash
source ./setup_env.sh
./.venv/bin/python tools/deploy_lemon_pi05.py \
  --config robot_control/config/<对应部署配置>.yaml \
  --auto-phases \
  --execute \
  --record-dir /home/descfly/Convert_data/online_<实验名>
```

若程序要求确认，输入 `RUN`。自动阶段模式下 Enter/Ctrl+C 是中止整次运行并保持当前位置，不用于人工切换阶段。

## 7. 每次部署必须记录

```markdown
### 实验：<日期时间>-<checkpoint>-<模式>

- 操作者：
- 主机：
- ROS/驱动版本：
- 策略服务端口：
- 策略 config：
- checkpoint 完整路径：
- checkpoint SHA-256：
- norm_stats 路径与 SHA-256：
- OpenPI 代码 commit：
- 部署 YAML：
- 阶段 agent 路径与版本：
- 模式：`shadow` / `execute`
- 是否输入 `RUN`：
- 录制目录：
- cam0/cam1/cam2 是否发布：
- UR 左右 joint_states 是否发布：
- O30 左右是否就绪：
- 起始姿态和右手是否持铲：
- 阶段切换记录：
- 策略输出与实际关节轨迹记录：
- 限幅/速度/轨迹时长设置：
- 结果：成功 / 部分执行 / 失败 / 中止 / 待核实
- 失败或异常：
- 视频/rosbag/phase_events 路径：
- 后续动作：
```

## 8. 结果判定

每次部署至少分别记录：

1. 是否成功建立左手支撑；
2. 铲子是否对准柠檬；
3. 铲子是否与案板保持足够平行；
4. 是否完成铲取；
5. 铲起后是否先抬离案板；
6. 是否移动到杯子上方并完成倾倒；
7. 左手是否在支撑阶段保持；
8. 是否出现局部波动、抽搐、关节限幅或动作中止。

离线 `val_loss` 和 `val_trajectory_cosine_similarity` 只能作为候选筛选依据。真机选择还要结合动作方向、接触安全、轨迹连续性、左右手配合和任务完成结果。

## 9. 当前结论

- 已有明确真机效果证据的主要是 `new65_from33000/9000`：方向总体正确，但铲子平行度和局部稳定性仍有问题。
- `phase147_from9000/6000` 已完成训练、下载并有对应记录目录；其完整真机效果需要逐条复核后再下结论。
- `phase214_base_30k/29000` 有部署尝试和异常记录，但没有足够证据证明完整任务成功。
- `2250` 有旧部署链路，但与新版阶段 agent 的组合属于实验性配置。
- 新腕部相机训练的 `lemon_wrist_reset_base_lora_50k` 尚未形成已确认的真机部署记录。
- `lemon_wrist_reset_phase_hold_50k/29500` 已完成一次真实部署测试，结果为失败并由操作者中止；后续训练不得只依据离线 loss 继续扩大步数。

后续任何“成功部署”结论都应同时附：策略服务日志、客户端日志、`phase_session.json`、`phase_events.jsonl`、录制目录和实际关节轨迹对比结果。

## 10. 各次 Pi0.5 训练的完整配置

本节把已有 checkpoint 或训练运行对应的配置集中记录。参数优先级为：训练目录中的 `task.json`/`env.sh` 和运行日志，其次是提交时的 `config.py`；没有证据的字段写为“未记录”。“LoRA”表示模型采用 Gemma 2B 语言骨干和 Gemma 300M 动作专家的 LoRA 变体；它不表示 checkpoint 只含小型 adapter 文件，本项目 checkpoint 仍保存完整参数树。

### 10.1 早期历史实验的模型、优化器和数据接口

本表描述早期历史实验，不能套用到第 12 节的新 32 维、arm-only 全量训练。

| 项目 | 已确认设置 |
|---|---|
| 模型 | PI0.5；`action_dim=64`（内部 padding），`action_horizon=50`，`max_token_len=256` |
| 输入 | `cam0/cam1/cam2` RGB（除明确写了 mask 的 curated 分支）、52 维状态（左右 UR 各 6 + 左右 O30 各 20）、任务 prompt |
| 输出 | 12 维双 UR 绝对关节目标，10 Hz；不预测 O30 手指动作 |
| LoRA 变体 | `paligemma_variant=gemma_2b_lora`，`action_expert_variant=gemma_300m_lora`；rank/alpha：语言 LoRA 16/16，动作专家 LoRA 32/32（来自模型配置） |
| 优化器 | AdamW；`b1=0.9`、`b2=0.95`、`eps=1e-8`、`weight_decay=1e-10`、全局梯度裁剪 1.0 |
| EMA | LoRA 训练关闭（`ema_decay=None`） |
| 随机种子 | 基础 `TrainConfig.seed=42`；个别历史启动是否覆盖未记录 |
| 日志/验证抽样 | 基础日志间隔 100；`pi05_lemon_lora` 实际配置为每 20 step 记录；服务器阶段任务验证采用 64 batches 并开启 seeded validation shuffle |
| 正则化 | AdamW 的 `weight_decay=1e-10` 和全局梯度裁剪 1.0；未发现 dropout 或额外正则项 |
| 普通 LoRA 可训练部分 | LoRA 参数、动作输入/输出投影和 time MLP；Gemma 主干的非 LoRA 参数冻结 |
| 视觉冻结 | 普通历史 A/B/C/D/F/G 分支默认视觉可训练；E、H 以及下表中的服务器 phase/wrist 任务显式冻结视觉。`lemon_wrist_reset_phase_hold_50k` 只训练视觉 head，SigLIP 大部分参数仍冻结 |
| 阶段监督 | 五个时间戳只把每帧映射到阶段 prompt，并对跨边界动作窗口执行终点保持；没有额外阶段分类损失，模型本身不会因为看到时间戳而自动切换阶段 |
| 数据处理 | 动作和状态按本轮 norm 统计归一化；任务完成后的复位动作不应作为训练目标。每个任务的样本数、划分和过滤以任务快照为准 |

普通单 prompt 分支使用：

```text
Scoop the lemon slice into the cup while the left hand supports it.
```

五阶段分支使用以下语义（具体历史任务可能在括号中有少量措辞差异）：

```text
state 0: ... Current phase: state 0 (initial approach and establish left-hand support).
state 1: ... Keep the left arm still. Current phase: state 1 (align the shovel to start scooping).
state 2: ... Keep the left arm still. Current phase: state 2 (scoop until the lemon slice is supported by the shovel).
state 3: ... Keep the left arm still. Current phase: state 3 (lift and move the lemon slice above the cup, ready to pour).
state 4: ... Keep the left arm still. Current phase: state 4 (pour the lemon slice into the cup).
```

五阶段训练中的“保持”是动作目标构造规则，不是自动阶段识别器，也不是部署侧的安全硬锁。部署时仍由人工回车或独立状态 agent 提供当前阶段；左右臂是否硬保持还取决于部署程序的 `phase hold` 配置。

### 10.2 历史本机训练分支

| 实验/代表 checkpoint | 数据与划分 | 初始化 | 可训练/冻结 | batch / workers | 学习率与总步数 | 验证、保存和保留 | 阶段 prompt/保持 |
|---|---|---|---|---|---|---|---|
| A `pi05_lemon_lora`（28500/33000/39500） | 当时 202 条；162 train，20 val，20 test；三路 RGB；单 prompt | 官方 `pi05_base`，兼容权重部分加载 | 普通 LoRA 规则；视觉可训练 | 2；workers 未记录 | 默认 cosine：warmup 1000，peak `2.5e-5`，decay 到 `2.5e-6`；先 20000 后续到 40000。历史续训覆盖值未完整记录 | 每 500 步验证/保存；旧版验证 10 batches；最终仅保留 28500/33000/39500 | 无阶段标签；无保持 |
| B `pi05_lemon_lora_curated`（19000/21500/24500） | 277 条；220 train / 28 val / 29 test；右腕 cam2 全局屏蔽，部分来源也屏蔽 cam1 | 官方 `pi05_base` | 普通 LoRA 规则；视觉可训练 | 4；workers 未记录 | 默认 cosine；warmup 1000，peak `2.5e-5`，decay 到 `2.5e-6`；目标 50000，日志实际到 25000 | 每 500 步验证/保存，64 val batches；计划综合分最多保留 20，实际仅留 3 份；因 CUDA/Dataset changed 未完成 50000 | 单 prompt；无阶段标签 |
| C `pi05_lemon_lora_new65_from33000`（9000 等） | 83 条来源数据；65 train / 9 val / 9 test；三路 RGB；采样权重 excellent=2.0、general=1.5 | A 的 33000；新建 AdamW，step 从 0 | 普通 LoRA 规则；视觉可训练 | 4 / 4 | warmup 100，peak `5e-6`，cosine 10000 步到 `1e-6`；存在目标 5000 与 10000 的恢复记录，不能把两种启动方式混为一次 | 每 250 步验证 64 batches 并保存；按 `val_loss_cosine_score` 选点，计划保留 3；实际目录多于 3 | 单 prompt；无阶段标签 |
| D `2250`（部署包） | 85 条旧四时间戳数据；74 train / 7 val / 4 test；排除 5/35 | C 的 9250；训练脚本和最终覆盖值不完整 | 镜像可确认普通 LoRA 规则；视觉是否实际冻结未记录 | 4；workers 未记录 | 可确认的镜像默认：warmup 100、peak `5e-6`、decay 10000 到 `1e-6`；总训练步数、最终覆盖值未记录 | 可确认默认每 250 步验证/保存、64 batches；最终保留策略和真实运行值未记录 | 四时间戳映射五条阶段 prompt；用户反馈“分阶段效果很好”；是否截断跨阶段窗口、是否改写左臂标签未记录 |
| E `phase189_from2250`（9250/9500/9750/10000） | 189 条新五时间戳；151 train / 19 val / 19 test | D 的 2250；新建 AdamW；沿用 2250 norm | 语言/动作 LoRA、动作投影、time MLP 可训练；视觉显式冻结 | 4 / 4 | warmup 100，peak `5e-6`，cosine 到 `1e-6`；10000 steps | 每 250 步验证 64 固定随机 batches 并保存；按综合分保留最佳 3，额外保留最终 10000 | 五阶段 prompt；跨边界动作窗口重复阶段终点；t5 后复位不训练。部署侧人工回车，state0 双臂，state1–4 仅右臂 |
| F `new31_from9000`（2000/4000/4500/5000） | 114 条（旧 83 + 新 31）；90 train / 12 val / 12 test；excellent=2.0、general=1.5 | C 的 9000；同实验中断后 resume | 普通 LoRA 规则；视觉可训练 | 4 / 4 | warmup 100，peak `5e-6`，cosine 5000 步到 `1e-6`；5000 steps | 每 500 步验证 64 batches 并保存；`keep_period=500`，按综合分最多 3；完成 5000/5000 | 单 prompt；无阶段标签 |
| G `rgbd_from9000`（6750/7250/7500） | 110 个来源切为 1391 片段；1082/156/153 train/val/test；RGB + 头部 depth | C 的 9000 | 普通 LoRA 规则；视觉可训练 | 2 / 2 | warmup 100，peak `5e-6`，cosine 15000 步到 `1e-6`；15000 steps | 每 250 步验证 64 batches 并保存；综合分最佳 3；最终 15000 因指标较差未保留 | 单 prompt；无阶段标签 |

D 的训练配置证据不完整，因此表中明确保留“未记录”，不能用同名配置推断最终真实运行参数。

### 10.3 服务器上的阶段训练分支

这些任务都通过 `/home/descfly/hmj/pi05/scripts/train_lemon_server.py`。该入口固定 `batch_size=4`、`num_workers=4`、`validation_batches=64`、`validation_shuffle=True`，并把 `phase_endpoint_hold=True` 写入策略元数据；除 `phase_hold` 外，`PI05_VISION_TRAINABLE` 默认是 `frozen`。

| 实验 | 数据 | 初始化 | 视觉/训练模块 | batch / workers | 学习率与步数 | 验证、保存、保留 | 阶段和保持 |
|---|---|---|---|---|---|---|---|
| `phase202_hq_base_30k` | 99 条（202+高质量）；89 train / 10 val | 官方 `pi05_base` | 视觉冻结；LoRA、动作相关模块和必要投影训练 | 4 / 4 | 基础 config 默认 cosine：warmup 1000，peak `2.5e-5`，decay 30000 到 `2.5e-6`；30000 steps | 每 1000 步验证/保存，64 batches；`val_loss` 最佳 3 + 最新 1 | 五时间戳阶段 prompt；终点保持 |
| `phase202_plus48_base_30k` | 147 条（99 旧 + 48 新 322–369）；新增数据当时允许无标注模式，但任务快照写 `phase_annotations_required=false` | 官方 `pi05_base` | 视觉冻结；LoRA/动作相关模块训练 | 4 / 4 | 基础 config 默认 cosine；30000 steps | 每 1000 步验证/保存；`val_loss` 最佳 3 + 最新 1；其它阈值未记录 | 任务描述称 five-boundary endpoint hold；新增数据的实际阶段标注覆盖范围以快照为准 |
| `phase214_base_30k` | 214 条；193 train / 21 val；完整五时间戳，训练帧 48370 / 验证帧 5170 | 官方 `pi05_base` | 视觉冻结；LoRA、动作专家、必要动作映射训练 | 4 / 4 | 基础 config 默认 cosine：warmup 1000，peak `2.5e-5`，decay 30000 到 `2.5e-6`；30000 steps | 每 1000 步验证/保存；`val_loss` 最佳 3 + 最新 1；W&B 关闭 | 五阶段 prompt；动作窗口到阶段终点保持，任务完成后的复位不训练 |
| `phase147_from9000`（6000） | 146 条（99 旧 + 47 新完整）；131 train / 15 val；排除 355 | `new65_from33000/9000`；重新建立 AdamW，不恢复父优化器/scheduler | 视觉冻结；LoRA 和动作专家相关参数训练；52-state/12-action 投影匹配则不重置 | 4 / 4 | warmup 300，peak `1e-6`，cosine 到 `3e-7`；6000 steps | 每 500 步验证/保存，64 batches；`val_loss` 最佳 3 + 最新 1 | 五时间戳阶段 prompt；终点保持；未标注数据不允许进入 |
| `lemon_wrist_reset_base_lora_50k` | 新腕部相机 224 总数，209 标注选中；188 train / 21 val | 官方 `pi05_base` | 视觉冻结；LoRA/动作相关模块训练 | 4 / 4 | warmup 1000，peak `1e-5`，cosine 到 `1e-6`；50000 steps | 每 500 步验证/保存；`val_loss_cosine_score`；最佳 5 + 最新；健康阈值：patience=0、loss tolerance=.005、max ratio=1.5、cosine tolerance=.001 | 五时间戳阶段 prompt；该任务没有额外左右臂硬保持规则 |
| `lemon_wrist_reset_phase_hold_50k`（29500 已部署） | 新腕部相机 209 条有效数据；188 train / 21 val | `new65_from33000/9000`；重新建立 AdamW | 仅视觉 head 可训练；SigLIP 大部分视觉编码器、Gemma 非 LoRA 主干冻结；LoRA/动作相关模块训练 | 4 / 4 | warmup 500，peak `2e-6`，cosine 到 `5e-7`；50000 steps | 每 500 步验证/保存；每 2500 步周期保留；综合 `val_loss_cosine_score`，最佳 5 + 最新 | `phase_endpoint_hold=true`；state0 将右臂目标替换为当前姿态以保持右臂，state1–4 将左臂目标替换为当前姿态以保持左臂。此为目标构造/部署约束，不是额外分类损失 |

### 10.4 新腕部相机视角后的两次训练（展开记录）

这两次训练使用同一批新腕部相机数据，但初始化和视觉训练范围不同，不能合并看待。

#### 训练一：`lemon_wrist_reset_base_lora_50k`

- **任务文件**：`/home/descfly/hmj/pi05/server_jobs/lemon_wrist_reset_base_lora_20k/task.json`；实际启动脚本：同目录 `run.sh`。
- **数据**：`ur_o30/lemon_move_wrist_reset_20261008`；总 224 条，按五时间戳筛选 209 条；188 train、21 val。数据源：`/home/descfly/Convert_data/outputs/lemon_move_wrist_reset_20261008`。使用三路新腕部视角 RGB，状态为 52 维，动作是 12 维双 UR 绝对关节目标。
- **初始化**：官方 `pi05_base`，路径由 `PI05_BASE_PARAMS` 指向 `shared/openpi-assets/checkpoints/pi05_base/params`；没有从旧相机 checkpoint 继承，也没有恢复旧 optimizer/scheduler 状态。
- **模型与冻结**：`pi05_lemon_lora` 的 `gemma_2b_lora + gemma_300m_lora`；`train_lemon_server.py` 默认 `PI05_VISION_TRAINABLE=frozen`，因此冻结所有匹配 `.*img.*` 的视觉参数；LoRA、动作专家相关参数、动作输入/输出投影和 time MLP 训练。EMA 关闭。
- **优化器与正则化**：AdamW，`b1=0.9`、`b2=0.95`、`eps=1e-8`、`weight_decay=1e-10`、global grad clip=1.0；seed 继承 42；没有记录额外 dropout 或正则化。
- **训练超参数**：batch size 4，num_workers 4；总 50000 steps；warmup 1000；peak learning rate `1e-5`；cosine decay 到 `1e-6`。`run.sh` 没有覆盖 `PI05_DECAY_STEPS`，实际沿用基础 `pi05_lemon_lora` 的 decay steps `30000`；日志/验证使用 64 个 validation batches，validation shuffle 开启。
- **checkpoint 策略**：`run.sh` 实际导出 `save_interval=500`、`validation_interval=500`、`max_checkpoints=5`、`checkpoint_metric=val_loss_cosine_score`、`keep_latest_checkpoint=true`；没有设置 `keep_period`。`task.json` 中曾写成 5000 步验证/保存，这是任务说明旧值，实际入口以 `run.sh` 环境变量为准。
- **阶段监督**：五个时间戳映射到 state0–state4 prompt，阶段边界处执行 endpoint hold；没有额外阶段分类损失，也没有 state0 右臂硬保持或 state1–4 左臂硬保持规则。
- **输出目录**：`/home/descfly/hmj/pi05_wrist_reset_local/results/pi05_lemon_wrist_reset_base_lora/lemon_wrist_reset_base_lora_50k`。这一实验没有形成已确认的真机部署结果。

#### 训练二：`lemon_wrist_reset_phase_hold_50k`

- **任务文件**：`/home/descfly/hmj/pi05/server_jobs/lemon_wrist_reset_phase_hold_local/run.sh`；这是本机训练入口，不是 032 服务器任务。
- **数据**：同一新腕部相机数据集和同一有效 209 条；188 train、21 val；任务快照中的 `annotations.json`、`splits.json`、`data_audit.json` 位于该任务目录。
- **初始化**：`/home/descfly/hmj/training/experiments/pi05_lemon_lora_new65_from33000/runs/lemon_new65_from33000_20260926/checkpoints/9000/params`，即旧腕部相机数据训练出的 `new65_from33000/9000`；只加载父权重，重新创建本轮 AdamW 和 scheduler。
- **模型与冻结**：仍是 `gemma_2b_lora + gemma_300m_lora`；`PI05_VISION_TRAINABLE=head`，视觉大编码器冻结，仅允许视觉 head 适配新相机布局；LoRA、动作专家相关参数、动作投影和 time MLP 训练；EMA 关闭。
- **优化器与正则化**：AdamW，`b1=0.9`、`b2=0.95`、`eps=1e-8`、`weight_decay=1e-10`、global grad clip=1.0；seed 42；无额外 dropout/正则化记录。
- **训练超参数**：batch size 4，num_workers 4；总 50000 steps；warmup 500；peak learning rate `2e-6`；cosine decay 到 `5e-7`。`run.sh` 没有覆盖 `PI05_DECAY_STEPS`，因此实际沿用基础 `pi05_lemon_lora` 的 decay steps `30000`；验证 64 batches，validation shuffle 开启。
- **checkpoint 策略**：每 500 steps 验证并写候选；每 2500 steps 通过 `keep_period=2500` 周期保留；按 `val_loss_cosine_score` 保留最佳 5 个；额外保留最新 checkpoint。该 run.sh 没有覆盖健康门槛，实际值为 `patience=0`、loss tolerance `0.0`、loss max ratio `inf`、cosine tolerance `0.001`。
- **阶段保持规则**：`phase_endpoint_hold=true`；state0 把右臂目标替换为当前右臂姿态，保持右臂；state1–state4 把左臂目标替换为当前左臂姿态，保持左臂。它是训练目标和部署约束，不是阶段分类器，也不是独立的力控安全层。
- **输出目录与真机记录**：训练输出为 `/home/descfly/hmj/pi05_wrist_reset_local/results/pi05_lemon_wrist_reset_phase_hold/lemon_wrist_reset_phase_hold_50k`；本次使用 `29500` 部署。真实记录：`/home/descfly/Convert_data/online_wrist_reset_29500`；shadow 记录：`/home/descfly/Convert_data/shadow_wrist_reset_29500`。结果是粗定位尚可，但精定位、接触力度、右手对齐和铲面姿态均失败，操作者中止。

两次实验的关键差异是：训练一从官方 base 开始且视觉编码器完全冻结；训练二从旧相机的 `new65/9000` 开始，只开放视觉 head，并额外改变了阶段保持目标。两者都使用新腕部相机数据和五时间戳阶段 prompt。

### 10.5 训练配置与 checkpoint 选择的解释

- `batch_size` 是每次参数更新同时处理的样本数；本项目服务器阶段任务固定为 4。`num_workers` 只影响数据加载并行度，不改变模型梯度目标。
- `warmup` 先逐步升高学习率，`peak_lr` 是最高学习率，`decay_lr` 是余弦衰减末值；父权重微调实验重新建立 AdamW，不能把父实验的优化器状态当成模型能力的一部分。
- `save_interval` 只决定何时写候选 checkpoint；`validation_interval` 决定何时计算验证指标。`keep_period` 是周期性保留点，`max_checkpoints`/`best_k` 是指标保留数量，`keep_latest_checkpoint` 是恢复用最新点。不同历史任务的策略不同，不能只看目录名猜保存规则。
- `val_loss` 越低通常越好，`val_trajectory_cosine_similarity` 越高通常越好；`val_loss_cosine_score` 是代码中用于综合排序的指标。它们都是离线指标，不能替代真机接触安全和任务成功率。
- 服务器脚本的冻结、学习率和保存参数均会写入结果目录的 `train_config.txt` 和 checkpoint 元数据；今后新实验应将该文件、任务快照、归一化文件和日志一起归档。


## 11. 2026-10-14：Haomin 17500 真机部署成功

### 11.1 结果与运行证据

用户明确反馈：“这次部署，彻头彻底地成功了。”记为铲柠檬入杯任务成功。当前推理进程加载 17500，当日已发现的 traces_haomin 也均指向 17500；15000 仅确认完成模拟推理，不记为真机成功。用户尚未逐次标记结果，测试次数、独立场景覆盖与成功率待补充。

- 本机 checkpoint：`/home/descfly/Downloads/pi05_haomin_copy/17500`。
- 服务器来源：`mengjie@47.116.73.163:26` 的 `/mnt/data/users/mengjie/haomin_copy/17500`。
- 对应训练运行：`/mnt/data/users/haomin/workspace/code/openpi/checkpoints/pi05_lemon_arm12_nextstate_filtered/lemon_arm12_nextstate_filtered_8gpu_20k_rerun/17500`。
- checkpoint SHA-256：`c493bd311c745137592325571882f138b3ccf0440a45d12bf1dce5a52e52b9d0`。
- norm_stats SHA-256：`c283be8ed19e1d8d709f3530b260a963d27fe5f4bb1796035bbaaf003f031b64`。
- 推理入口：`/home/descfly/hmj/pi05/scripts/serve_lemon_arm12_policy.py`。
- 输入适配：`/home/descfly/hmj/pi05/src/openpi/policies/lemon_arm12_policy.py`。
- 执行入口：`/home/descfly/hmj/ur/tools/deploy_lemon_pi05.py`。
- 部署配置：`/home/descfly/hmj/ur/robot_control/config/lemon_pi05_haomin_17500_single_prompt.yaml`。
- 最新完整 trace：`/home/descfly/Convert_data/traces_haomin_17500_20261014_111354`，包含 metadata.json、summary.json、commands.csv、feedback.csv 和双臂曲线。

### 11.2 实际部署参数及异常保留

三路 RGB 均启用。机器人接口输入 52 维，模型前提取 `[0:6] + [26:32]` 共 12 维双臂实测角度，再使用本 checkpoint 的分位数归一化。模型内部 action_dim=32，输出 12 维双臂绝对关节角（rad），不预测手指动作。

单一 prompt：`Scoop the lemon slice into the cup while the left hand supports it.`。没有阶段 agent、没有回车切阶段，也没有 state0/state1–4 分臂保持。预测 50 步，执行 20 步，10 Hz，trajectory_duration_s=0.15，延迟补偿开启，保持当前手指姿态。

**实际 trace 的 max_arm_step_deg=4，不是初始生成配置时的 2°。** 本记录按实际运行值填写，不修改任何控制参数。最新记录 failure=null、feedback_errors={}，每臂发送 1354 个目标，左臂 23 个、右臂 663 个被限幅。发送目标与同时刻反馈差的 RMSE 分别为左 0.3743°、右 2.1012°，含正常跟随延迟，不是任务精度或力控指标。

当日 `111307`、`111325` 两次 trace 记录 `RuntimeError: left: UR 外部控制程序或速度缩放失效`，分别发送 9、17 个目标。保留这些运行异常，不把当日全部 trace 都判为成功；最新 `111354` 没有记录此异常。用户报告的任务成功与程序日志无异常分别作为证据记录。

15000、17500 都已下载部署参数和归一化，每份约 11.59 GiB，未下载 train_state。44 个参数/归一化文件 SHA-256 校验通过；两者模拟推理均返回有限的 `(50, 12)` 动作。

## 12. 同事成功训练与第一次全量微调的差异

本节“第一次”指 `pi05_lemon_wrist_reset_full_ft/lemon_wrist_reset_full_ft_8gpu_30k_abs`，不是后来的 `_32/..._v5`。以第一次日志、metrics、checkpoint 元数据及同事这次 W&B 保存的实际配置为证据，不将后来修改的 env.sh 默认值倒推为历史配置。

### 12.1 配置对照

| 项目 | 第一次全量微调 | 同事本次成功 checkpoint 所属训练 |
|---|---|---|
| 训练入口 | scripts/train_lemon_server.py 组装任务后调用 scripts/train.py | scripts/train.py pi05_lemon_arm12_nextstate_filtered |
| 初始化 | 官方 pi05_base，部分加载兼容 64 维模型 | 同一官方 pi05_base，32 维模型，CheckpointWeightLoader |
| 训练层 | 全量；视觉、Gemma 2B、Gemma 300M 动作专家可训练 | 同样全量，freeze_filter=Nothing，不是 LoRA |
| 真实 state | 52：双臂 12 + 双手 40 | 12：仅双臂关节 |
| 模型 action_dim | 64，真实动作 12 | 32，真实动作 12，后 20 维 padding |
| 动作标签 | 原始 LeRobot action[t] 绝对关节目标 | 原始 observation.state[t+1] 的双臂实测关节角，仍是绝对量 |
| 静止处理 | 原始标签及已有 episode 划分 | 删除指令未变且实测状态基本静止的帧，移除末帧 |
| 数据及划分 | 224 总条数中选 209；188 train/21 val；65964/7524 帧 | 224 条、65397 帧全用于训练；没有独立 val |
| 全局 batch / GPU | 8 / 8，即每卡 1 | 64 / 8，即每卡 8，实际启动覆盖源码的 batch=32 默认值 |
| 学习率 | warmup 1000 后固定 2.5e-5，metrics 可核实 | warmup 1000 到 2.5e-5，cosine 至 20000 时 2.5e-6 |
| 总步数 | 30000 | 20000；部署选 17500；最终目录名 19999，因循环从 0 编号 |
| EMA | 关闭，第一次 train_state 的 ema_params=None | ema_decay=0.99；保存供推理的 params 使用 EMA 参数 |
| 归一化 | state 52/actions 12，原始数据分位数统计 | state 12/actions 12，对新标签和新数据重新计算分位数统计 |
| 验证/保存 | 每 500 验证；5000/10000/15000，20000 起每 1000 保存；不按 val 排名决定是否保存 | 无独立验证循环；每 2500 和最后一步保存，keep_period=2500 |
| 日志 | metrics.jsonl 含 train/val loss、val cosine、lr | W&B 记录 loss、grad_norm、param_norm 等训练指标；没有 val loss/val cosine |

两次均为三路 RGB、单一任务 prompt、不使用五时间戳阶段监督、绝对关节角、horizon=50、max_token_len=256、discrete_state_input=True。AdamW b1=0.9、b2=0.95、eps=1e-8、weight_decay=1e-10、梯度裁剪=1。

### 12.2 动作标签与静止过滤

同事处理后的输入是原始时刻 t 的图像与双臂状态，标签是原始 t+1 实测双臂角度。先取原始下一帧标签，再过滤行；不是过滤后重新把下一保留帧当标签，也没有执行 action-state。

过滤条件：12 维原始 action 相邻帧完全相等，且 max(abs(arm_state[t+1]-arm_state[t])) <= 0.0001 rad。原始 77243 帧删除 11622 个符合条件的过渡及 224 个末帧，得到 65397 帧。保留了 1591 个“指令未变但机械臂仍在动”的过渡。三路视频使用相同保留索引，保留帧压紧为 10 Hz，原始 source_timestamp_ns 保留。

这使模型学习下一帧真实到达的位置，可能减少原始指令提前量、保持指令及执行延迟带来的标签偏差。新动作标签必须配套重新计算归一化；不是沿用旧动作统计只改文件名。

### 12.3 动作头尺寸的证据和更正

第一次 full_ft_8gpu_train_tmpfix.log 明确记录官方 action_in_proj/kernel 为 (32,1024)、action_out_proj/bias 为 (32,)、action_out_proj/kernel 为 (1024,32)，目标模型分别为 (64,1024)、(64,)、(1024,64)。这三个参数因不匹配被跳过并随机初始化，其余匹配参数加载预训练值。

同事这次 32 维保持与官方动作头兼容。此前将原因说成“官方 64 改成 32 导致动作头随机初始化”不正确，实际第一次是“官方 32 改成自定义 64”。真实动作维度两次都是 12。新代码 compute_loss 仍对全部 32 维平均，并非只对有效 12 维计算 loss。

### 12.4 对效果改善的解释及边界

优先关注：下一帧实测角度监督加静止过滤；32 维模型保留官方动作投影结构；只使用双臂状态，减少不预测的手指状态输入。学习率衰减和 EMA 也可能改善后期稳定性。这是依据实现的机制分析，没有逐项消融，不能认定单项为唯一原因。

第一次 30000 步约消费 24 万样本窗口，同事到 17500 约消费 112 万；按训练帧数粗略折算约 3.64 和 17.13 遍，实际受 shuffle/drop_last 影响，不能只比较 step 数。部署侧本次使用 4° 单步限幅，也不能把全部提升归因于训练。

本次没有独立验证集，原先 209 条筛选及 188/21 划分未沿用，全部 224 条均用于训练，包括原先留作验证的数据。因此不能直接比较两次 loss，也不能由训练 loss 或当前成功推导新场景成功率。后续应记录多次独立场景真机结果；验证泛化需使用没有参与训练的数据。

### 12.5 可复查文件

同事服务器代码根目录：`/mnt/data/users/haomin/workspace/code/openpi`。

- 启动：examples/lemon/train_nextstate_filtered_8gpu.sh。
- 训练：scripts/train.py。
- 配置：src/openpi/training/config.py，pi05_lemon_arm12_nextstate_filtered；实际命令额外使用 --batch-size 64 --num-train-steps 20000 --overwrite。
- 输入输出：src/openpi/policies/lemon_policy.py。
- 数据重建：examples/lemon/build_next_state_dataset.py。
- 归一化：scripts/compute_norm_stats.py。
- 数据处理清单：data/lerobot/ur_o30/lemon_wrist_nextstate_no_stationary/conversion/manifest.json。
- 本次实际配置：wandb/run-20261014_000542-5qfjsvaa/files/config.yaml；run ID 5qfjsvaa，项目 pi05-lemon-arm12-full-ft。

第一次服务器代码根目录：`/mnt/data/users/mengjie/workspace/pi05_wrist_reset_full_ft/pi05`；启动为 server_jobs/lemon_wrist_reset_full_ft_30k/run.sh，训练适配为 scripts/train_lemon_server.py，主循环为 scripts/train.py。文件后来已修改，历史参数应查看运行证据。

第一次历史日志：`/mnt/data/users/mengjie/workspace/pi05_wrist_reset_full_ft/full_ft_8gpu_train_tmpfix.log`。

第一次历史指标：`/mnt/data/users/mengjie/workspace/pi05_wrist_reset_full_ft/results/pi05_lemon_wrist_reset_full_ft/lemon_wrist_reset_full_ft_8gpu_30k_abs/metrics.jsonl`。
