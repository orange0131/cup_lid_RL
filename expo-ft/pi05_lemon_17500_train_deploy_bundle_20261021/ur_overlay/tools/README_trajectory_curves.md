# 三类关节轨迹对比

所有曲线使用角度（度），左臂、右臂各一张图，每张图包含六个关节。按同一经过时间比较，保留响应延迟；目标命令使用阶梯曲线，真实反馈使用连续曲线。误差汇总包含 RMSE、MAE、95% 绝对误差和最大误差。

这里的 GELLO 指令是经过映射、平滑、限速后发给 UR 的绝对关节目标。GELLO 原始编码器角度属于主手坐标，不能直接和 UR 角度比较。历史 rosbag 没有记录原始 GELLO 输入，因此这些曲线不能还原映射前后的差值。

## 1. 遥操 follow：GELLO 指令与当时真实执行

按原流程启动 UI、Driver 和 GELLO。另开一个终端，仅录制四个机械臂 topic：

```bash
cd /home/descfly/hmj/ur
source ./setup_env.sh
mkdir -p records
export FOLLOW_BAG="/home/descfly/hmj/ur/records/gello_follow_$(date +%Y%m%d_%H%M%S)"
ros2 bag record -o "$FOLLOW_BAG" \
  /left/joint_states /right/joint_states \
  /left/scaled_joint_trajectory_controller/joint_trajectory \
  /right/scaled_joint_trajectory_controller/joint_trajectory
```

等待四个 topic 订阅成功，正常遥操两臂。结束后松开 GELLO、等待机械臂静止，在录制终端 Ctrl+C 并等待 rosbag 正常收尾。随后在同一终端执行：

```bash
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG"
```

这一步只读数据，不连接或控制机器人。终端打印结果目录，里面有 `left_follow.png`、`right_follow.png`、对应的 `*_follow.csv` 和 `report.json`。

也可以直接分析旧的数采 rosbag，例如：

```bash
export FOLLOW_BAG=/home/descfly/company-remote-2/real/scoop-lemon/origin-data/wrist_reset_20261008/rosbag/episode1
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG"
```

`report.json` 中的 `follow_command_vs_feedback` 对应图中目标与反馈的同时刻误差，包含正常跟随延迟。ROS_DOMAIN_ID 必须与 Driver、UI 保持一致。

## 2. 数据 replay：历史记录与重新执行

UI 只负责开启双臂 Driver 和双手，准备好右手握铲、左手抵柠檬片的手部姿态。停止 GELLO 遥操及其他部署程序，UI 可以保持开启，测试期间不要操作 UI 的机械臂运动按钮。本次 UI 监控连接方式已经更新，首次使用前重启一次 UI，使空闲连接不占用流式命令 topic。

UI 的“恢复控制程序”可能临时发送保持目标；更新后恢复成功或失败都会释放这次创建的命令发布器，保留 Driver 和反馈连接。若还看到旧的 `/ur_arm_client_*` 发布器，先关闭并重启旧 UI，使修复生效。终端 `ROS_DOMAIN_ID` 必须与 UI 相同；本次运行的 UI 使用 44，可在终端 `source ./setup_env.sh` 前执行 `export ROS_DOMAIN_ID=44`。

终端直接执行，无需手动打印起点或手动回位：

```bash
cd /home/descfly/hmj/ur
source ./setup_env.sh
export FOLLOW_BAG=/home/descfly/company-remote-2/real/scoop-lemon/origin-data/wrist_reset_20261008/rosbag/episode1
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG" \
  --mode raw --execute --move-to-start \
  --output "/home/descfly/Convert_data/replay_episode1_$(date +%Y%m%d_%H%M%S)"
```

脚本自动读取并打印当前双臂姿态及历史数据起点。检查通过后输入 `REPLAY`，先按默认 3°/s 的目标步进速度依次返回左、右臂的数据起点，停稳后自动回放。回位过程使用短时域流式目标；反馈过期、控制状态异常、跟随误差过大或超时都会停止并尝试保持当前位置。初始化过程不计入 replay 时间轴，历史绝对关节轨迹保持原样。

若 rosbag 开头只有反馈、尚未记录到控制指令，脚本会跳过这段无法重放的前缀，以首条指令时刻的实际反馈作为回位起点，并打印跳过的秒数。`report.json` 的 `skipped_uncommanded_prefix_s` 记录该值。重试复用同一个输出路径时，自动创建 `_01`、`_02` 等新目录，保留旧结果；以终端打印的实际目录为准。若 `sent_commands` 为 0，则尚未测试回放跟随性能，不能用保持起点时的误差判断控制好坏。

回位是关节空间移动，没有碰撞路径规划；输入 `REPLAY` 前检查当前姿态到数据起点的路径。灵巧手不接收新动作，但手掌会随机械臂移动，因此左手抵住柠檬片的接触位置可能改变。脚本不会替你重新找到柠檬片。

回放默认要求起点每轴误差不超过 2°；运行时反馈过期、原目标偏离反馈超过 5°、调度迟到超过 0.1 秒，均停止后续命令并尝试保持当前位置。Ctrl+C 同样停止并保持。只回放双臂，不重放灵巧手或相机。去掉 `--move-to-start` 则保留手动恢复起点的模式。

`left_replay.png`、`right_replay.png` 包含四条曲线：历史 action、历史实际反馈、本次实际下发目标、本次实际反馈。`raw` 按原命令节奏和轨迹时域发送；历史 action 和本次下发目标应基本重合，调度延迟会产生轻微偏移。

报告中的 `replay_vs_original` 表示历史实际轨迹与此次实际轨迹的差异；`replay_sent_vs_feedback` 表示此次目标与此次反馈的跟随差异。中断也保存已经取得的反馈、图和 CSV，完整性以报告 `completed`、`passed` 为准。

若要专门核对部署端限幅和频率的影响，可改用：

```bash
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG" \
  --mode policy \
  --policy-config robot_control/config/lemon_pi05_haomin_17500_single_prompt.yaml \
  --execute --move-to-start
```

这个模式只使用部署端的频率、时域和关节限幅，**没有模型推理**，也不保证采样网格与 LeRobot 相机网格一致。

## 3. 策略推测与执行：模型输出、下发目标和真实反馈

复用现有 `--trace-dir`。以下是已经配置好的 haomin checkpoint；`STEP` 在两个终端取相同值，可选 `15000` 或 `17500`。

终端一启动模型推理服务：

```bash
cd /home/descfly/hmj/pi05
STEP=17500
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.65 HF_HUB_OFFLINE=1 \
./.venv/bin/python scripts/serve_lemon_arm12_policy.py \
  --checkpoint "/home/descfly/Downloads/pi05_haomin_copy/$STEP" \
  --port 8001
```

UI 启动 Driver 和三个相机，手动准备起点和铲子；停止 GELLO 遥操，再在终端二执行：

```bash
cd /home/descfly/hmj/ur
source ./setup_env.sh
STEP=17500
./.venv/bin/python tools/deploy_lemon_pi05.py \
  --config "robot_control/config/lemon_pi05_haomin_${STEP}_single_prompt.yaml" \
  --execute \
  --trace-dir "/home/descfly/Convert_data/traces_haomin_${STEP}_$(date +%Y%m%d_%H%M%S)"
```

输入 `RUN` 后才执行。退出后查看 trace 目录中的 `left_joints.png`、`right_joints.png`、`commands.csv`、`feedback.csv` 和 `summary.json`。这份配置为单 prompt，不启用阶段 agent。

三条曲线分别是模型输出（已反归一化）、限幅后发送的目标、实际反馈。`model_vs_feedback` 包含模型目标到执行反馈的总差异，`sent_vs_feedback` 反映发送后跟随差异，`clipped_commands` 是模型输出与下发目标不同的命令数。图中仅展示实际消费的 action chunk 点，不展示尚未下发的预测点。

已有 trace 可离线重画，不启动机器人：

```bash
./.venv/bin/python tools/compare_pi05_joints.py /实际的trace目录
```

## 结果判断

- follow 就明显跟不上：先检查遥操目标速度、UR speed scaling、轨迹时域和跟随延迟。
- follow 正常、raw replay 不一致：检查起点、环境、速度滑块、回放调度及反馈覆盖。
- raw replay 正常、policy replay 偏差大：检查部署限幅、发送频率和轨迹时域。
- 模型输出与下发目标差异大：部署限幅改变了模型动作；下发目标与反馈差异大则继续查控制链路。
- 三条策略曲线基本重合但任务仍失败：关节执行链路可能正常，继续检查模型预测、相机输入、动作语义和数据分布。

曲线一致只能证明关节跟随，不能证明铲柠檬任务正确。历史有接触轨迹的现场条件需要人工复原；所有真机执行都由你在终端确认后进行。
