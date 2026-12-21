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

打开 [独立 UI](http://127.0.0.1:8876/)，确认 Subtask 14999、Train RTC、每轮 8 步、Home、fast、录制开启、相机空闲，点击启动模型。服务只在本机 19769 端口推理。空闲时从另一终端运行以下命令，以模拟观测验证已加载的模型及 RTC 前缀。执行期间不要运行探测。

```bash
bash scripts/dual.sh probe
```

### 接管与审核

在现场单独核对踏板 A、B、C 的实际事件，结束诊断后再启动手套输入。优先使用 PCsensor 的 by-id 节点；无读取权限时使用本机 X11 会话中设备节点匹配的 PCsensor 键盘。手套脚本仅启动 Manus 和 V4 映射。原部署、遥操控制器及其他驱动不可同时写入机械臂或手。首次执行前需现场验收双侧映射、跟踪方向、踏板切换及停止行为。

```bash
bash scripts/dual.sh pedal
# Ctrl+C 退出踏板诊断
bash scripts/dual_glove.sh
```

在 UI 启动执行会驱动硬件。Home 和初始过渡结束、RTC 开始后才处理踏板。A 进入人工控制，再按 A 保持当前目标，再按可继续人工控制。C 从人工或保持状态回到策略，过期推理结果会丢弃。B 正常结束，RTC 运行满 120 秒也会结束。踏板不承担急停功能。UI 取消或异常中断的回合不进入训练。

从 UI 找到本次执行的输出目录，设置 `EPISODE`。确认录制完成并且失能报告通过，按现场结果选择一次。可选 `success`、`failure`、`spill` 分别给出 +1、0、−1，`discard` 跳过且不删除原记录。已审核文件不能通过再次审核覆盖或撤回。

```bash
EPISODE=".local/episodes/<本次执行目录>"
bash scripts/dual.sh review "$EPISODE" success
```

审核后终端显示本机累计保留的轮数和批次进度。丢弃和中止的回合不计数。前 9 个有效回合可以连续采集，凑齐 10 个后按下节同步一次。训练以服务器收到的未处理回合数为准。本机计数不代表上传或训练完成。双臂版采集端不等待远程更新，可以沿用当前策略采集下一批。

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

启动后先解码专家示范，首批 10 个审核回合到齐后才加载四卡模型。随后每收到 10 个新回合触发 20 次 learner 更新。每次执行 20 次 critic 更新、1 次编辑器及温度更新。VLA 每批使用 16 个专家窗口和 48 个在线自主成功窗口，缺少符合条件的在线样本时跳过该次 VLA 和 LoRA 更新。人工接管回合用于 critic 和编辑器，全回合排除出自主成功监督。保持、等待恢复和结束帧不作为动作标签。专家示范不进入 RL 回放。最近 10 万步用于回放，每批保存恢复点，每 20 个回合保留长期检查点。恢复依赖原有的 `work/accepted`、专家清单与检查点。

### 候选策略切换和回滚

训练日志的 Published 行给出文件名、SHA-256 和 VLA 步数。快照含 VLA 可训练参数、LoRA、视觉编码器、编辑器和目标 critic。本机仍从本机 14999 加载冻结参数，使用 8 个原始候选和 8 个编辑候选，保留已承诺的 RTC 前缀。不会自动切换权重。确认当前回合结束、设备已失能，停止独立模型和 UI 后切换版本。先做模拟观测验证，现场验收后再执行。

```bash
export RL_POLICY=expo-10.safetensors RL_SHA256='<日志中的 64 位 SHA-256>'
bash scripts/dual.sh fetch-policy
DUAL_POLICY="$RL_SHA256" DUAL_WEIGHTS="$PWD/.local/policies/$RL_SHA256.safetensors" bash scripts/dual.sh ui
# 点击启动模型，在另一个同样设置了 RL_SHA256 的终端验证
DUAL_POLICY="$RL_SHA256" bash scripts/dual.sh probe
```

回滚时同样停止独立模型与 UI，按以下方式重启，再点击启动模型。

```bash
unset DUAL_WEIGHTS DUAL_POLICY
bash scripts/dual.sh ui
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
