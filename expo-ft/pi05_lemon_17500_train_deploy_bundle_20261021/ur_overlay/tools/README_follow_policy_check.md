# GELLO 遥操轨迹与 follow policy 一次性核对

脚本：`tools/check_follow_policy.py`。默认离线分析，加 `--execute` 后还需要在终端输入 `REPLAY` 才发送真实运动命令。这里不会启动模型、相机或手部控制。

简化方式：UI 开启 Driver 和双手、停止遥操后，可以保持 UI 开启，使用 `--execute --move-to-start` 自动读取姿态、缓慢返回数据起点并回放。默认回位目标步进速度 3°/s，保持手部指令不变；首次使用更新后的程序需重启 UI。完整指令见 [三类轨迹对比](README_trajectory_curves.md)。不加 `--move-to-start` 时仍要求手动恢复起点。

## 1. 用 GELLO 录制一条短轨迹

按原流程启动双 UR Driver 和 GELLO UI。先用简单、无接触的双臂动作检查，建议 10–30 秒；记住起始姿态。随后可以检查实际任务轨迹，但需要人工复原柠檬、铲子、杯子和双手姿态。

可以使用原数采 UI 录制完整 rosbag。如果只核对机械臂，在另一个终端执行下面的四话题录制即可，不录相机和深度：

```bash
cd /home/descfly/hmj/ur
source ./setup_env.sh
# 必须与当前 Driver/GELLO 使用同一个域。当前 setup_env 默认 0；
# 如果你启动 Driver 时指定了别的 ROS_DOMAIN_ID，这里也设置为相同值。
echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID"
ros2 topic list | rg '^/(left|right)/(joint_states|scaled_joint_trajectory_controller/joint_trajectory)$'

export FOLLOW_BAG="/home/descfly/hmj/ur/records/gello_follow_$(date +%Y%m%d_%H%M%S)"
mkdir -p /home/descfly/hmj/ur/records
echo "这次 rosbag：$FOLLOW_BAG"
ros2 bag record -o "$FOLLOW_BAG" \
  /left/joint_states /right/joint_states \
  /left/scaled_joint_trajectory_controller/joint_trajectory \
  /right/scaled_joint_trajectory_controller/joint_trajectory
```

等录制器显示订阅成功后，再接合 GELLO，移动两臂；松开 GELLO，停稳后在录制终端按 Ctrl+C，等待录制正常结束。两侧都必须有命令和实际关节反馈。

## 2. 离线读取与检查

在刚才的终端中执行；如果换了终端，先把 `FOLLOW_BAG` 设置成实际录制目录。

```bash
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG"
```

输出双臂消息数、原命令轨迹时域、公共时间长度和报告路径。`report.json` 还包含起始六轴角度、命令间隔、原命令与同时刻反馈的差值。命令通常领先真实反馈，该差值本身不代表控制故障。

## 3. 回放原始命令

更新后的 UI 空闲监控客户端不创建流式命令发布器，可以保持开启；停止 GELLO 和其他运动程序后即可回放。如果仍提示其他发布器，检查是否尚有旧版 UI 或遥操连接。下面也保留独立 Driver 的操作方式，现有 rosbag 无需重录。

先查看离线报告中的双臂起点，用 UI 或示教器手动恢复起点并停稳，保持双手和现场与采集时一致。退出所有机械臂控制/遥操/部署 UI，等待 UI 管理的 Driver 完全退出。

**终端 A：独立启动双 UR Driver，回放期间保持这个终端运行。** 示教器需要处于 Remote Control 模式。两个终端的 `ROS_DOMAIN_ID` 必须一致；如果原来指定过其他域，继续使用那个值。

```bash
cd /home/descfly/hmj/ur
source ./setup_env.sh
./start_dual_ur_driver.sh
```

如果提示已有 Driver，先在原 Driver 终端按 Ctrl+C 并等待退出，再启动，避免两份 Driver 同时运行。

**终端 B：运行回放。** 设置实际 rosbag 路径，例如本次已录制的目录：

```bash
cd /home/descfly/hmj/ur
source ./setup_env.sh
export FOLLOW_BAG="/home/descfly/hmj/ur/records/gello_follow_20261008_103523"
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG" --mode raw --execute
```

以后也可以先在独立终端启动 Driver，再开 UI 进行遥操；UI 退出只清理自己管理的 Driver，独立启动的 Driver 可以继续运行。回放时停止所有遥操和运动操作；空闲监控 UI 可以保持开启。

脚本会再次检查当前关节与原起点的偏差（默认每轴不超过 2°）、Driver 机器人身份、Remote、安全模式、外部控制程序、速度缩放、反馈新鲜度和其他命令发布器。通过后输入 `REPLAY`。

新客户端首次等待关节反馈最多 10 秒，以容纳 ROS/DDS 启动发现延迟；运行时仍按 0.2 秒检查反馈新鲜度。报错“未收到 /right/joint_states”表示反馈缺失或过期，不表示示教器处于 Local；若首次等待仍超时，用 `ros2 topic echo /right/joint_states --once` 检查右臂反馈和 ROS 域。

`raw` 使用 rosbag 接收时间安排命令，保留原目标、原命令频率和原 `time_from_start`；只重发双臂命令，不发布历史 `/joint_states`、相机、手部或 `/clock`，保证测到的是真实反馈。

时间零点取公共反馈窗口内首条可回放指令的时刻；开头尚无指令的反馈前缀不参与回放。脚本打印并在报告中记录跳过长度，自动回位使用该时刻的实际关节角。重试时已有输出目录会自动加编号，不覆盖旧记录。

## 4. 用 Pi0.5 发送参数回放

再次手动恢复起点及现场状态，然后执行：

```bash
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG" --mode policy --execute
```

`policy` 使用源消息 header 时间轴和 `sample_hold`，按照部署配置采样同一批录制目标，复用实际部署的 `bounded_arm_target` 和 `publish_joint_stream_target`。默认配置是 `robot_control/config/lemon_pi05_deploy.yaml`：10 Hz、0.15 秒轨迹时域、相对当前反馈每轴限幅 2°。若真机部署使用另一份配置，明确指定同一份：

```bash
./.venv/bin/python tools/check_follow_policy.py "$FOLLOW_BAG" \
  --mode policy \
  --policy-config robot_control/config/lemon_pi05_new65_9000_auto_phase_deploy.yaml \
  --execute
```

这里核对的是部署端从目标关节角到真实 UR 反馈的链路。没有模型推理、动作预测误差、相机同步或推理延迟；采样网格从双臂公共反馈起点开始，可能与 LeRobot 的相机帧网格有偏移，因此不能当作模型或完整数据转换验证。

## 5. 看结果

每次运行创建一个新的 `records/follow_check_<模式>_<时间>/`，不会覆盖先前结果：

- `report.json`：双臂总体及每轴 RMSE、MAE、95% 绝对误差、最大误差、反馈覆盖范围、是否完整运行、是否通过默认 2° 误差阈值。
- `left_comparison.csv`、`right_comparison.csv`：每个实际反馈样本对应的原轨迹、回放轨迹及六轴差值，单位度。
- `commands.csv`：实际发送时间、计划时间、左右臂、轨迹时域、是否被 policy 限幅、速度缩放和发送目标。

按相同经过时间比较，原始轨迹使用线性插值；不自动对齐延迟、不把 ±360° 当作等价姿态。订阅接收时刻和原 header 时刻有小量传输误差，接触条件和速度滑块不同也会影响结果。比较两种模式时保持现场和速度滑块一致。

两种模式都一致，说明这条录制轨迹上的底层跟随可复现；raw 一致但 policy 偏差大，优先看采样频率、轨迹时域、限幅次数和时间轴；两者都偏差大，再检查控制状态、速度缩放、起点及负载。关节轨迹通过也需要你人工检验末端轨迹和任务效果。

Ctrl+C、反馈过期、控制状态异常、原目标与当前反馈每轴差值超过 5°、调度迟到超过 0.1 秒，会停止发送后续目标并尝试保持当前位置；保持失败会明确报告，需要现场急停处理。脚本不会自动回位、自动重新接合或追赶过期命令。`--max-tracking-error-deg` 和 `--max-lateness-s` 可明确调整，默认先保守核对。

脚本退出码：0 表示离线检查成功，或完整回放且误差/反馈覆盖通过；1 表示中止、执行错误或核对未通过。先阅读 `stop_reason` / `hold_failures`，再看指标；中止情况下保存的指标仅覆盖已执行部分。

本地自检（不运动）：

```bash
./.venv/bin/python tools/check_follow_policy.py --self-test
./.venv/bin/python -m pytest -q tests/test_check_follow_policy.py
```
