# 双 UR 柠檬入杯：EXPO-FT 双端启动手册

更新日期：2026-10-28。适用代码：`/home/descfly/ws/expo-ft`。

当前方案：**服务器运行 π0.5 推理和 EXPO 异步训练；机器人电脑运行 ROS、相机、动作执行和视觉 reward。** 本地 5090 暂不运行策略模型。初始化使用已经训练好的 `17500`，不是重新从官方 pi05_base 开始。

2026-10-26 已通过 17500 权重加载、两次完整 EXPO 更新、更新后动作检查及 34 项软件测试。212 条成功标注轨迹已完成数据加载验证。真机闭环、独立失败集 reward 准确率、checkpoint 保存恢复仍待验证。原 SFT 约 80% 成功率不能直接视为当前 EXPO 的成功率。

## 1. 两端分别启动什么

| 所在机器 | 需要保持运行 | 作用 |
| --- | --- | --- |
| GPU 服务器 | `run_server_async.sh`，通过 Blackwell 包装入口启动 | 加载模型和数据，监听 8102，选择动作，异步更新参数 |
| 机器人电脑 | 原有双 UR Driver、三路相机节点、必要的手部保持程序 | 真实硬件接口，沿用 17500 成功部署环境 |
| 机器人电脑 | SSH 隧道终端 | 本机 8102 转发至服务器 localhost:8102 |
| 机器人电脑 | `run_client.sh`，交互式终端运行 | 读取相机/关节、执行 12 维动作、计算 reward、等待人工复位 |

不需要另外启动原来的 `serve_lemon_arm12_policy.py` 或 `deploy_lemon_pi05.py`。EXPO 服务已经包含策略推理，EXPO 客户端替代原来的策略执行程序。不要让旧策略、GELLO 遥操或 UI 运动操作同时向双臂发送目标；底层驱动、相机和空闲监控可以继续运行。

通信与学习流程：

```text
机器人：三路 RGB + 左右臂关节
    → SSH 隧道 → 服务器 π0.5：生成 8 个候选，每个预测 50 步
    → EXPO 编辑器：增加 8 个修改候选
    → Q 网络评分：选一个方案，执行前 8 步
    → 逐步发送 12 维关节目标 → 客户端限幅 → 双 UR
    → 下一次观测及 reward，与实际下发命令组成轨迹
    → episode 结束整理入 replay → 后台更新 → 刷新服务器推理参数
```

π0.5 使用成功轨迹更新；Q 网络和编辑器利用带奖励的经验学习。`17500` 只提供 SFT 策略初始化，不包含已经学好的 EXPO Q 网络和编辑器。离线两步验证只证明更新能执行，没有产出经过充分训练的 EXPO 策略。

## 2. 路径与连接参数

| 项目 | 当前值 |
| --- | --- |
| SSH | `ssh shicheng@47.116.73.163 -p 27` |
| 服务器代码 | `/mnt/data/users/shicheng/workspace/code/expo-ft` |
| 服务器数据 | `/mnt/data/users/shicheng/workspace/data/lemon_move_wrist_reset_20261008` |
| 服务器权重 | `/mnt/data/users/shicheng/workspace/code/expo-ft/17500` |
| 成功清单 | 服务器代码目录下 `.deploy/validation-20261026/success_manifest.json` |
| 机器人代码 | `/home/descfly/ws/expo-ft` |
| WebSocket | 两端均使用 `127.0.0.1:8102`，由 SSH 转发 |
| ROS 域 | `ROS_DOMAIN_ID=44`，与实际 Driver 和相机保持一致 |
| 左 / 右 UR | `172.16.0.8` / `172.16.0.5` |
| 动作 | 左 6 维、右 6 维，绝对关节位置，rad |
| 目标频率 / 执行窗口 | 10 Hz / 8 步，`delay=0` |

SSH 登录的机器必须是 EXPO 监听 8102 的同一网络环境；如果后续更换为另一台 GPU 主机，需要相应调整转发目的地。

## 3. 机器人端先准备底层环境

使用原来成功运行 `17500` 的完整机器人项目，按原流程启动双 UR Driver 和三路相机。准备抓铲、手部保持姿态和机械臂起始位置。

**仓库里的 `pi05_lemon_17500_train_deploy_bundle_20261021/ur_overlay` 是源码覆盖包，不是完整机器人工作空间。** 当前包内没有 `launch/dual_ur_control.launch.py`，也不保证带有 `.venv`。不要直接将包内 `start_dual_ur_driver.sh` 当作已经可用的一键启动入口。原完整机器人项目的实际路径及相机启动命令尚未确认，因此这里沿用原现场 UI/Driver 启动流程，不编造 launch 命令。

在已经激活原 ROS Jazzy / Python 3.12 环境的终端执行下列检查。客户端需要能导入 ROS 的 `rclpy`、`cv_bridge` 和原有 OpenCV；不要激活服务器的 Python 3.11 训练环境。

```bash
cd /home/descfly/ws/expo-ft
export ROS_DOMAIN_ID=44
export RMW_FASTRTPS_USE_SHM=0

python -c 'import sys, rclpy, cv_bridge, cv2; print(sys.executable); print("ROS Python imports OK")'
ros2 topic list
ros2 topic echo /left/joint_states --once
ros2 topic echo /right/joint_states --once
ros2 action list
```

应能看到：

```text
/left/joint_states
/right/joint_states
/cam0/color/image_raw
/cam1/color/image_raw
/cam2/color/image_raw
/left/scaled_joint_trajectory_controller/follow_joint_trajectory
/right/scaled_joint_trajectory_controller/follow_joint_trajectory
```

最后两项是 action，由 `ros2 action list` 检查。可分别运行 `ros2 topic hz /cam0/color/image_raw`、`ros2 topic hz /cam1/color/image_raw`、`ros2 topic hz /cam2/color/image_raw`，看到持续帧率后 Ctrl+C 退出各检查。仅有 topic 名称不代表在正常发布。

首次补齐客户端 Python 依赖时，在原 ROS 可用的虚拟环境中执行：

```bash
python -m pip install -r scripts/lemon/requirements-client.txt
```

客户端不需要安装 JAX、训练版 Torch 或复制 17500 权重。OpenPI client 源码需位于 `expo_ft/agents/vla/openpi/packages/openpi-client/src`（独立依赖，不随本仓库提交）。若是全新克隆的机器人端，可先获取与服务器一致的固定版本；已有目录时先核对版本，不覆盖本地修改：

```bash
if [ ! -d expo_ft/agents/vla/openpi ]; then
  git clone --branch expo_ft https://github.com/pd-perry/openpi.git expo_ft/agents/vla/openpi
  git -C expo_ft/agents/vla/openpi checkout 46407a41183b037313a383ff679683f2773b766d
fi
git -C expo_ft/agents/vla/openpi rev-parse HEAD
```

随后可执行不接硬件的环境自检：

```bash
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
python -m scripts.lemon.smoke_env
```

预期结果包含 `synthetic_success: true`、`total_reward: 1`、`robot_connected: false`。这仅检查合成观测和 reward/环境逻辑，不代表网络或真机验收。

配置核对：

- `configs/robot/lemon_17500_bridge.json`：bridge 路径、RGB、10 Hz、最大单步关节变化 4°、观测最大年龄 0.5 秒、命令 watchdog 1 秒。
- `configs/robot/lemon_17500_deploy.yaml`：三路相机 topic、机器人配置路径、`keep_hands_current: true`。
- `configs/reward/lemon_fixed_1280x800/config_rgb.json`：主相机原始 1280×800 RGB，cam0 映射至 reward 的 main。杯位、分辨率、裁剪范围需要与标定一致。

部署 YAML 的 `server_port: 8001` 是原部署配置保留字段；当前 bridge 不启动旧模型客户端，EXPO 通信用下文的 8102，不需要额外启动 8001 服务。

## 4. 服务器端启动 EXPO

在机器人电脑新开终端登录；保持这个终端交互运行，或在已配置的 tmux 会话内运行：

```bash
ssh shicheng@47.116.73.163 -p 27
```

以下命令全部在服务器执行。先看 `nvidia-smi`，确认 GPU 7、1、2、3、4 可用；这些是上次验证用卡，不代表现在一定空闲。

```bash
cd /mnt/data/users/shicheng/workspace/code/expo-ft
source .venv/bin/activate
nvidia-smi

export CUDA_VISIBLE_DEVICES=7,1,2,3,4
export EXPO_FSDP_DEVICES=4
export EXPO_BATCH_SIZE=8
export EXPO_UTD_RATIO=1

export EXPO_SFT_CHECKPOINT="$PWD/17500"
export EXPO_DATASET=/mnt/data/users/shicheng/workspace/data/lemon_move_wrist_reset_20261008
export EXPO_DEMO_MANIFEST="$PWD/.deploy/validation-20261026/success_manifest.json"
export EXPO_NUM_DEMOS=2
export EXPO_REPLAY_CAPACITY=10000

export OPENPI_DATA_HOME=/mnt/data/users/shicheng/.cache/expo-ft-openpi
export JAX_COMPILATION_CACHE_DIR=/mnt/data/users/shicheng/.cache/jax-cudnn98
export TMPDIR=/mnt/data/users/shicheng/workspace/scratch/expo-ft-tmp
mkdir -p "$TMPDIR"
export NCCL_SOCKET_IFNAME=lo
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1

export EXPO_BIND_HOST=127.0.0.1
export EXPO_PORT=8102
export EXPO_CONTROL_HZ=10
export EXPO_EPISODE_STEPS=600
export EXPO_MAX_STEPS=100000
export EXPO_RUN_NAME="lemon_online_$(date +%Y%m%d_%H%M%S)"
mkdir -p .deploy/logs
set -o pipefail

bash scripts/lemon/with_blackwell_runtime.sh \
  bash scripts/lemon/run_server_async.sh \
  2>&1 | tee ".deploy/logs/${EXPO_RUN_NAME}.log"
```

说明：

- 可见设备的第一张卡负责推理，其余四张负责 FSDP 更新。上述配置对应物理 7 推理、1/2/3/4 训练。
- **不要绕开 `with_blackwell_runtime.sh`。** 它加载已经验证的 NCCL 2.28.9、cuDNN 9.8.0、CUDA 12.8 库；此服务器普通入口可能加载不兼容的旧库。
- 首次联调沿用已经通过完整更新验证的两条 demo 配置。所有 212 条数据已经验证，不必再次上传；全量初始化见第 8 节。
- 600 是 episode 的动作步数上限，10 Hz 下名义约 60 秒；实际耗时随网络/推理变长。EXPO 总步数上限是 100000，不是训练更新次数。
- 不要添加 `--offline_smoke_steps=2`：该参数用于无机器人验证，结束后直接退出，不进入在线流程。
- 模型加载和首次编译可能耗时数分钟。服务器先做推理预热，再创建 WebSocket 环境；看到 `Creating environment...` 后检查是否已监听 8102。

可在另一个服务器终端检查：

```bash
ss -ltnp 'sport = :8102'
```

预期监听 `127.0.0.1:8102`。不需要把 8102 开放到公网。

## 5. 机器人端建立 SSH 隧道

在机器人电脑另开终端，保持运行：

```bash
ssh -N -T -p 27 \
  -o Compression=no \
  -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=15 \
  -o ServerAliveCountMax=3 \
  -L 127.0.0.1:8102:127.0.0.1:8102 \
  shicheng@47.116.73.163
```

无输出且不退出通常是正常状态。`Address already in use` 表示本机 8102 已被占用，先确认是否已有同一个隧道；不要重复启动。隧道存活不等于远端 EXPO 已完成加载，应结合服务器监听检查和客户端连接日志判断。

## 6. 机器人端启动 EXPO 客户端

在另一个已经激活原 ROS/Python 环境的终端执行。**这个入口会连接真实机械臂并可能调用 hold；按人工复位提示的 Enter 后会进入真实任务执行，不是只看画面的预览模式。**

```bash
cd /home/descfly/ws/expo-ft
export ROS_DOMAIN_ID=44
export RMW_FASTRTPS_USE_SHM=0
export EXPO_SERVER_HOST=127.0.0.1
export EXPO_PORT=8102
export EXPO_CONTROL_HZ=10
export EXPO_EPISODE_STEPS=600
export EXPO_UR_DRIVER_CONFIG="$PWD/configs/robot/lemon_17500_bridge.json"
export PYTHONUNBUFFERED=1
mkdir -p .deploy/logs
set -o pipefail

bash scripts/lemon/run_client.sh \
  2>&1 | tee ".deploy/logs/client_$(date +%Y%m%d_%H%M%S).log"
```

客户端应打印 `Connected to ...; serving operations.`，随后提示：

```text
请手动复位机械臂并准备一片柠檬、空杯和抓铲姿态；确认机器人已可控后按 Enter 开始本轮：
```

每轮流程：

1. 在原系统完成复位、放置一片柠檬、清空杯子和手部准备；停止其他机械臂运动命令源。
2. 在 **机器人客户端终端** 按 Enter。程序稳定确认空杯后才进入执行；30 秒内无法确认会报错。
3. 每次新观测计算 reward。柠檬稳定入杯后奖励一次 1，成功结束；未成功则每步为 0，到步数上限结束。
4. episode 结束保持当前位置，再次等待人工准备。没有自动清杯、自动抓铲或自动回零。
5. 服务器在首次 episode 结束且 replay 足够后启动后台更新；训练图首次编译可能较慢。新参数用于后续采样，已经生成的动作窗口不会中途重新生成。

## 7. 首次联调观察什么，怎样停止

先完成原 SFT 的 8 步执行基线和当前链路的实际时延核对，再进行长时间在线训练。当前文档和命令没有新增只读 shadow 模式，`smoke_env` 也不是端到端网络测试。

2026-10-28 本机到 SSH 27 端口的测速：三次 8 MiB 分别约 8.03、9.06、8.08 MB/s；128 MiB 耗时 5.63 秒，约 23.86 MB/s。关闭 SSH 压缩，写入远端 `/dev/null`。这是一次短时吞吐测试，不是长期实时性承诺。

三路 224×224 RGB 每步约 452 KB，10 Hz 约需 4.52 MB/s，带宽已有余量；但每步观测上传、动作 RPC、每 8 步的候选推理都影响实际节拍。当前 `delay=0`，不应把“执行 8 步”理解为 8 步只通信一次，也没有自动移植旧部署的时间延迟补偿。

关注训练记录中的 `timing/network_ms`、`timing/loop_time_ms` 和推理耗时。日志在 episode 结束集中刷新，不保证每步实时打印。出现状态过期、相机超时、`No command within watchdog timeout` 时，先排查实际时延/相机/驱动；不要直接放宽保护阈值来掩盖问题。reward 连续帧确认也要求足够密集的新观测。

输出位置：

```text
服务器：.deploy/logs/<EXPO_RUN_NAME>.log
服务器：checkpoints/lemon/<EXPO_RUN_NAME>/checkpoints/
机器人：.deploy/logs/client_<时间>.log
```

启动脚本开启模型和 replay 保存，模型间隔设为 1000 环境步，实际在 episode 边界处理。可以在 **服务器训练终端** 按 Enter，申请在下一次 episode 结束时强制保存；如果要保存已经学习过的模型，应先确认更新线程已有成功更新。等待 `Saved agent checkpoint at step ...`，同时确认没有保存错误。不要与机器人客户端的“Enter 开始下一轮”混淆。

正常停止建议选择一轮已经结束、客户端正在等待人工复位时：

1. 确认所需 checkpoint 已保存；如果尚未保存，提前在服务器申请下一轮结束保存。
2. 机器人客户端终端 Ctrl+C，确认退出并检查机械臂处于保持状态。
3. 服务器训练终端 Ctrl+C，检查训练进程退出和 GPU 占用释放。
4. 最后关闭 SSH 隧道；底层驱动/手部保持程序按现场原流程处理。

**Ctrl+C/异常退出不保证保存最新模型和未完成轨迹。** 当前代码正常达到 max_steps 有保存路径，异常清理主要关闭链路并停止更新。checkpoint 保存恢复尚未做完整验收；开始长时间训练前先验证一次实际保存和恢复。软件 hold 不能替代硬件急停；动作异常时按现场已有停机流程处理。

## 8. 后续扩大数据或恢复训练

首次联调通过后，如果希望将清单里的 212 条成功标注轨迹全部用于初始化，在启动服务器前改为：

```bash
export EXPO_NUM_DEMOS=0
export EXPO_REPLAY_CAPACITY=100000
```

`0` 表示读取清单内全部轨迹；清单不包含 12 个待核验拆分片段。全量有 74876 transitions，容量至少要容纳这些记录并留出在线数据空间。逐条加载验证已通过，但全量长期驻留内存的训练配置尚未验证；不要把两条 demo 的显存/内存结果当作全量结果。

每次新训练使用新的 `EXPO_RUN_NAME`。恢复时使用原 run 名称并向入口传 `--resume`，而不是覆盖原目录：

```bash
# 在第 4 节环境变量设置完成后；先将 run 名替换为真实已保存目录名。
export EXPO_RUN_NAME=替换为已有运行名称
bash scripts/lemon/with_blackwell_runtime.sh \
  bash scripts/lemon/run_server_async.sh --resume
```

这是代码提供的恢复入口，尚未端到端验证；确认日志实际恢复到预期模型 step 与 replay 后，再连接真机。不要把 SFT 的 `17500` 当作 EXPO run 的 resume 路径，它没有对应的 RL 优化器和 replay 状态。

## 9. 常见现象

| 现象 | 检查方向 |
| --- | --- |
| 客户端一直 `Server not reachable` | 服务器是否加载完成、8102 是否监听、SSH 隧道是否指向同一机器 |
| `Missing Blackwell runtime library` | 使用已部署服务器目录，核对包装脚本所需的独立库；参见离线验证文档 |
| 看不到 joint_states / 相机 | 原 Driver/相机节点是否启动，ROS 域是否一致，当前 Python 是否能导入 ROS |
| `Another robot_control package is loaded` | 使用独立客户端进程，避免混入另一份 robot_control 包 |
| 空杯确认超时或 reward 不触发 | 主相机分辨率、RGB、杯位 ROI、遮挡、新帧时间戳和帧间隔 |
| watchdog / 超龄状态 | 查看网络、推理耗时和 ROS 数据新鲜度；先停止并定位原因 |
| checkpoint 目录已存在 | 新运行更换 run 名；确需恢复才使用原 run 名和 `--resume` |
| 已连接但等待 Enter | 正常人工复位流程；服务器连接成功不会自动清杯或回零 |

更多依据：[离线验证报告](lemon_offline_validation.md)、[17500 适配说明](lemon_checkpoint_17500.md)、[reward 说明](lemon_reward.md)。
