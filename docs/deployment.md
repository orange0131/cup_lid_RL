# 新电脑部署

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
