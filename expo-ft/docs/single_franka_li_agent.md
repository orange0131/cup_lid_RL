# 单左 FR3v2：EXPO 服务端与 li-agent 客户端

该入口使用杯盖任务的 7499 full-FT 权重，27 负责 EXPO 模型和 learner，本地 li-agent-mono 负责设备适配与 Workbench 记录。当前验收使用 shadow：传输观测、生成并返回动作，不调用运动接口。reward 采用本地 li-agent 的 OpenRouter Jev 适配。

## 目录与契约

- 本地 EXPO：`/home/litchi/expo-ft/expo-ft`。
- 本地客户端：`/home/litchi/expo-ft/li-agent-mono`。
- `ssh 27` 当前用户为 `zhaohuan`；服务目录为 `/mnt/data/users/zhaohuan/workspace/code/expo-ft`。不要依赖当前失效的 `~/workspace` 链接。
- 只读权重：`/mnt/data/users/junyu/workspace/code/tomato-openpi/checkpoints/pi05_single_franka_cap_fullft_v1_20hz_b256/junyu_junyu_cap_fullft_v1_20hz_b256_s42_run01_1022_200310/7499`。
- 只读数据：`/mnt/data/users/junyu/workspace/code/tomato-openpi/data/cup_grasping_v1`。

路径默认值维护在 `scripts/single_franka/remote_env.sh`。有效状态／动作是 `left_fr3v2_joint1` 至 `left_fr3v2_joint7` 的绝对关节弧度；模型 padding 为 32，预测 50 步，训练采样率 20 Hz。主相机和左腕 RGB 使用原部署的 OpenCV INTER_AREA 等比例缩放、居中补边至 224×224；右腕占位图 masked。使用配套七维 quantile norm、离散状态 token、256 token 长度和无 EMA 的 full-FT 配置。

任务文本为 `Pick up the cup lid and place it on the cocktail glass.`。两端握手校验维度、频率、关节名、文本摘要、norm stats 摘要及 shadow/train 模式；不一致会拒绝创建环境。

## 服务环境

27 已有项目独立 `.venv`。重新安装时，先确认 `expo_ft/agents/vla/openpi` 是 `pd-perry/openpi` 的 `46407a41183b037313a383ff679683f2773b766d`，再运行：

```bash
ssh 27
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
/mnt/data/public_tools/miniconda3/bin/uv sync --locked --python 3.11 --group test
```

Blackwell 使用项目内 cuDNN 9.8.0.87、NCCL 2.28.9 和系统 CUDA 12.8。重建项目私有运行库：

```bash
/mnt/data/public_tools/miniconda3/bin/uv pip install --python .venv/bin/python \
  --target .deploy/blackwell-runtime --no-deps nvidia-cudnn-cu12==9.8.0.87
/mnt/data/public_tools/miniconda3/bin/uv pip install --python .venv/bin/python \
  --target .deploy/blackwell-nccl --no-deps nvidia-nccl-cu12==2.28.9
```

启动脚本通过 `scripts/lemon/with_blackwell_runtime.sh` 加载这些库，不修改系统安装。若默认代理不可达，在当前安装终端配置可用代理。模型与 tokenizer 缓存在 `OPENPI_DATA_HOME`。

## 三个终端启动 shadow

终端一，27 上检查 GPU 使用情况后启动。默认物理 GPU 7 推理、1/2/3/4 更新，需要五张有足够空闲资源的卡：

```bash
ssh 27
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
nvidia-smi
export CUDA_VISIBLE_DEVICES=7,1,2,3,4
bash scripts/single_franka/run_shadow.sh
```

命令加载真实 7499，使用明确标为 synthetic 的 fixture 做两步完整 EXPO 更新，再监听 `127.0.0.1:8102`。首次编译较慢，看到 `EnvClient listening` 后再连接。每次默认生成新 Run 名；`EXPO_RUN_NAME` 可指定尚不存在的名称。

终端二，本地建立隧道并保持前台运行：

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 127.0.0.1:18102:127.0.0.1:8102 27
```

终端三，本地用已录制的一帧测试整个通路：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --uri ws://127.0.0.1:18102 --mode shadow \
  --recorded-shadow /home/litchi/ZH/remote-2/datasets-pi05/cap_lerobot_v2.1
```

`--recorded-shadow` 明确标记离线时钟和 episode 0/frame 0，不代表现场新鲜观测。现场只读验证时，先按 li-agent 的 `docs/quickstart/pi05-single-franka.md` 提供原单臂与相机 ROS 话题，再重启一轮服务器，客户端改为：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
export ROS_DOMAIN_ID=43
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --uri ws://127.0.0.1:18102 --mode shadow
```

shadow 只订阅反馈和图像，拒绝 step，不 reset 或发送保位指令。一次实际 EXPO 推理返回有限 `50×7` 动作后两端退出，随后在隧道终端 Ctrl-C。报告在远端 `.deploy/single-franka/runs/<Run>/update_validation.json` 和 `shadow_validation.json`，本地记录在 `$LIA_HOME/runs/`。报告只证明软件更新与只读推理，不证明任务成功。

## 在线训练的剩余条件

reward 采用 `typesafe/jev-1.14`，由 li-agent 工作站发送历史图像和七维实测关节；密钥只保存在该工作站 `.env`。成功定义为杯盖已对准目标杯口并落座，允许末端继续接触。选择 `--reward jev` 后会在创建本体前检查模型访问，独立采集 10 Hz 历史，并在默认 60 秒回合结束、确认停止后调用评分；未知或接口失败不会写为失败奖励。配置与离线重放步骤见 li-agent 的 `docs/quickstart/pi05-single-franka.md`。模型访问、成功／失败标注校验和控制时序通过之前，不启动真机在线训练。

RTC 杯盖任务要求 `deferred_reward_protocol=1`，控制契约中的 `task_reward` 必须匹配 `cap_jev_v3`、概率门槛 0.8、固定分值和全部终端／事件奖励。自动成功要求 outcome=success 且 phase=5，两者概率均至少为 0.8，终端 +1；普通失败 −0.5，本回合将目标杯碰倒 −1，替代普通失败扣分。事件 `lift=+0.1`、`at_cup=+0.2`、`empty_grasp=−0.1`、`drop=−0.3` 各每回合至多一次，通过概率门槛后不乘概率。事件概率取非初始历史帧概率总和，客户端按累计概率首次达到门槛的确认帧映射 `transition_index`，服务器在入库前检查事件顺序，并在 `EpisodeSink.flush_transitions()` 前原子核对基准分、概率、金额、索引及去重。搬到杯口和掉落均要求更早拿起证据；正常落座不算掉落，后续重试成功不取消此前空抓或掉落惩罚。证据不足进入人工复核，通信、采集和控制失败排除回合，不写作负奖励。人工选项为 1 成功、2 普通失败、3 杯子倾倒、其他丢弃，采用相同终端分值。

`success` 独立于 reward 数值，RTC 上传回合写入明确 `episode_success`，replay 恢复优先使用该标签。成功／失败由明确标签决定，不能从阶段分或扣分后的 reward 阈值重新推断。原始响应、人工判定来源、事件概率及分值保留；终端打印分项任务奖励，Wandb 增加 `reward/terminal`、`reward/lift`、`reward/at_cup`、`reward/empty_grasp`、`reward/drop`。`reward/milestone_return` 是所有事件分值的有符号总和，`training/return` 还包括运动惩罚。

新 reward 使用新 `EXPO_RUN_NAME` 从所选 SFT 权重开始，不加 `--resume`。本地 quickstart 提供完整指令；不迁移旧 checkpoint 或重新标注旧 replay。

现有 EXPO RPC 逐步请求动作和观测。20 Hz 是模型数据契约，不是跨网络控制频率保证；现场须满足 50 ms 步长预算、新鲜反馈和停止超时。必要时应将动作块执行及逐步 reward/transition 采集放到本地，再异步传输。不能通过修改训练频率、放宽陈旧阈值或伪造时间戳掩盖延迟。

原数据的 action 来自下一采样状态，不是在线实际下发命令。正常启动只用首帧初始化形状，随后清空 replay；不会把原数据标成成功或混入在线 RL。合成 fixture 仅在 `EXPO_SYNTHETIC_VALIDATION=1` 且有限离线验证时可用。未来在线 transition 记录限幅后实际提交目标、后续观测和确定的 reward。

## 双杯盖 Sharpa 奖励配置

`configs/reward/two_lid_sharpa.task.json` 是机器人侧 `single_franka_two_lid_sharpa.jev.json` 的奖励契约。成功要求先将大银盖放到右侧透明杯上，再用小银帽封住大盖顶部开口。当前版本为 `two_lid_sharpa_jev_v4_review`：自动视觉判定尚未通过验收，所有终局必须人工确认；成功 +1、普通未完成 −0.5、杯子碰倒 −1，也可丢弃回合。`milestone_rewards_enabled=false` 禁止把未校准阶段分写入 replay，原始视觉判定保留在记录中。服务器同时核验人工复核来源、版本和终局金额，不接受客户端绕过该门控。任务成功与人工辅助资格继续使用独立元数据。

`configs/reward/two_lid_sharpa.motion.json` 定义 `two_lid_sharpa_motion_v1`：输入 30 Hz 的 29 维绝对命令，只对前 7 个机械臂关节计费，防止 22 个手指坐标稀释机械臂晃动代价，也不惩罚正常合手。沿用速度 0.6／1.0 rad/s、加速度 5／20 rad/s² 的软／全额门槛，每周期扣除 `(1/30)/120 * (0.03*Cv + 0.07*Ca)`；120 秒最多扣 0.1。人工、保持、接管过渡及不连续来源时间不参与差分。奖励不替代执行层约束。

新入口选择 `single_franka_sharpa.py` 和 `expo_single_franka_sharpa.py`，不能仅替换旧 7 维／20 Hz 启动脚本的 checkpoint 路径。启用时必须新建 run，不加载旧 replay 或旧 7 维专家池。机器人端 GELLO＋手套输入及共同接管控制权仍须现场验收。

## 软件检查

```bash
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src"
JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest \
  tests/test_single_franka.py tests/test_single_franka_bootstrap.py tests/test_offline_validation.py -q
```

本地使用 `pixi run --locked -e expo-ft expo-ft-check`，覆盖契约拒收、shadow 禁止运动、reward 必填、实际命令限幅、一次性 reward 和清理，不连接真机。

阶段奖励的独立 CPU 检查：`JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_deferred_rewards.py -q`，验证回填位置、原子拒绝、一次性消费、协议协商和成功标签恢复。

## RTC delta 权重与本地 RTC

`scripts/single_franka/run_rtc.sh` 默认使用 `.deploy/checkpoints/pi05_single_RTC`，本机入口默认使用 `/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC`。这套约 6000 步权重的部署元数据标注 `checkpoint 5999`，客户端使用 `config.rtc5999.json`。模型配置 `configs/model/expo_single_franka_rtc.py` 保留 checkpoint 固定版本的 Pi0/Gemma 和随机前缀训练损失，采样接入 EXPO 的多候选零前缀路径。normalization asset 从 deployment_identity 读取。输出还原必须提供产生该请求时的实测状态；缺失即拒绝。Replay 更新历史动作块时，各块使用自己的观测起点计算 delta。

这一部署复用旧客户端 latest-wins／时延丢头机制，不启用 RealTimeEXPOFTLearner。当前模型预测 H=50，`replan_steps=8`，critic 和 edit actor 对前 C=8 步训练与评分；编辑候选只替换 50 步预测的前 8 步。本地按来源时间对齐，控制频率保持 20 Hz。VLA 的 SFT 监督长度保留 5999 的 50 步，区别于论文 H=16、C=8；执行窗口与 VLA 监督长度分别配置。5999 作为新 SFT 初始化，优化器不按原 SFT step 续跑。

`run_rtc.sh` 默认 `batch_size=64`、`utd_ratio=20`、`transitions_per_update=40`。每保留 40 条新 transition 获得一次 learner 调用额度，跨回合保留余数；丢弃回合不计入额度。完整回合写入 replay 并落盘后，在轮末执行额度，训练条件不足时保留额度并继续采集。每次调用从在线 replay 抽取 1280 个 critic 样本并拆成 20 个 minibatch；VLA 正常取 16 个独立专家样本和 48 个在线自主成功样本；缺少完整在线自主成功窗口时跳过 VLA，即使专家池有数据也不做纯专家更新，edit actor 仍更新一次。edit actor 使用最后一个在线 critic minibatch，不使用专家样本。预算完成后只发布一次最新权重，再开始下一轮。每个 checkpoint 保存独立的 `update_schedule.json`；缺少该状态的旧 RL checkpoint 不能按此调度续训，使用新的 run 从所选 SFT 初始化。

在线 replay 默认容量为 100000 条，采用环形覆盖与均匀有放回采样；磁盘上的逐 transition 记录用于保存与恢复，不自动进入采样。采样资格按环形缓冲的实际时间顺序判断，排除尚缺未来动作／观测的最新窗口；VLA 自主成功样本另要求完整 H=50 的真实动作窗口，不能跨终止或包含人工／保持步骤。此入口只预取一个 critic batch。SFT 示教不填入在线 replay；独立专家池仅供 VLA 行为监督，不计入在线采集步数、K 更新额度或 replay 容量。没有新增论文的 10 回合热身。

`local_rtc_protocol=1`、checkpoint identity SHA256、norm SHA256、training_action_semantics=delta 和 wire_action_semantics=absolute 均参与握手。本地 `reset` 启动有界控制回合；服务器用 `rtc_poll` 取得推理请求，用 `rtc_result` 交付整块，主控制线程不会等待这些 RPC。`rtc_episode` 在确认停止和评分后分页上传完整 transition；`rtc_ack` 消费一次回合。中止回合不入 replay。服务器保持推理和训练更新分卡，并在推理请求之间取得新参数快照。

回合上传支持协商 `rtc-observations-zlib-v1`：32 条一页、相邻相同观测去重、RGB 图像无损压缩；没有共同编码时沿用原 8 条一页格式。服务器限制解压大小并验证页边界、图像尺寸及完整回合语义，再写入 replay。`RTC upload` 日志分别列出 RPC（包括客户端编码）、解码、校验耗时；`RTC replay insert` 记录锁等待和插入时间，`Episode boundary` 记录 buffer 落盘、日志和 checkpoint 耗时，不能将编码时间再加到 RPC 时间上。

checkpoint 由拥有 learner 训练状态的更新线程保存并等待 commit。更新线程等待主线程取走待发布权重、或等待新回合时，继续响应 checkpoint 请求；保存不依赖下一次推理。推理缓存仍限制为当前使用和一份待发布缓存。每个保存请求独立确认，错误回传给调用者，超时请求不会确认后续保存。`Checkpoint ... worker queue wait` 与 `save/commit` 分别记录排队、实际保存时间；600 秒仅作为异常保存超时上限。周期保存失败会报错并在后续回合重试，最终保存失败会退出并报错。

5999 客户端复用本地 `deploy.py` 的整段轨迹接口，握手还要求 `execution_mode=timed_trajectory` 和 `speed_scale=1`。本地 20 Hz 监控与续期不依赖网络逐步确认；回放 actions 是提交轨迹在下一周期的参考目标，observations 是实际关节／图像，二者不互相替代。接受延迟超过一个回放周期或状态不确定时排除整个回合；控制器参考与实测对齐仍需真机验收。本地四分之一速演示不直接用于原定 20 Hz、50 步时间尺度的在线训练。

正式运行 `seed_replay=False`，原 SFT 数据提供初始化观测，最新 50 条成功示教另外进入独立 VLA 专家池，均不进入 RL replay。RTC 配置启用 `vla_autonomous_only=True` 与 `vla_allow_missing=True`：RL 就绪检查只依赖在线 replay，不再等待在线成功；VLA 正样本不足不会阻止 critic／edit actor。任务成功标签和 reward 保留真实结果，另用 `vla_eligible` 控制监督资格：人工救回回合不会成为自主成功示范。成功窗口全部被覆盖后再次跳过 VLA，直到在线池重新具备合格窗口。

`run_rtc.sh` 的 `EXPO_DATASET` 默认指向 `/mnt/data/users/zhaohuan/workspace/data/cap_lerobot_v2.1`，可显式覆盖。`config_task.vla_expert` 默认固定为最新 50 回合、VLA batch 16 个专家窗口＋48 个在线成功窗口。按 `meta/episodes.jsonl` 的 `source_start_ns` 排序，以 episode index 打破并列；不按上传时间或文件 mtime 排序。当前 300 回合数据选中 episode 250～299，共 22326 帧、19876 个完整 H=50 窗口。窗口在专家池中均匀有放回采样，不跨回合、不补齐末尾；“16 个样本”是 16 个动作窗口，不是 16 条完整示教。专家成功依据为用户确认。

专家加载器逐回合校验关节顺序、20 Hz 标签时间、来源时间、视频帧数及 `action[t] = state[t+1]` 的既有 SFT 标签语义。两路图像只在启动时解码一次，按现有 RGB letterbox 规则保存在独立 CPU 内存中，当前约 6.26 GiB；每次采样复用 5999 的 delta、quantile normalization、状态分词和补零变换，50 步标签共同减去窗口起始状态。VLA 的 SFT 监督仍为 H=50，critic 和 edit actor 的窗口仍为 C=8。专家不构造 reward、done、next observation 或人工接管标签；给 critic 使用前必须另行核对动作语义和奖励。

正常混采保持 16/48；没有完整在线自主成功窗口时跳过 VLA，不单独重复旧专家监督。在线采样有放回，只要存在合格完整窗口即可恢复混采，不要求 48 个不同窗口，也未新增成功回合数门槛。`training/vla_expert_samples`、`training/vla_online_success_samples`、`training/vla_update`、`training/vla_batch_mode` 记录实际的 16/48 或 0/0 路由；专家池存在但缺在线成功时为 `no_online_success`。`batch_size != 64`、非零 `offline_ratio` 或关闭 `actor_success_only` 会拒绝启用本实验，避免专家误入 RL 分支。合成 smoke 测试显式关闭专家加载。

每个新 run 的 `checkpoints/vla_experts.json` 固定保存专家回合集合、源文件大小/mtime、元信息 SHA256、SFT/norm 身份和混采比例；恢复时严格比较。已有且缺少此契约的 run 应使用新 `EXPO_RUN_NAME` 从所选 SFT 开始，而不是直接 `--resume`。原始 Parquet 和视频只读，专家图像不写入 RL checkpoint；恢复时从固定源数据重新加载。源文件仍需保持不变。

可在服务器用现有环境独立验证全部 50 条专家数据（CPU，不连接机器人、不执行 learner 更新）：

```bash
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
JAX_PLATFORMS=cpu .venv/bin/python -m scripts.single_franka.validate_vla_experts \
  --dataset /mnt/data/users/zhaohuan/workspace/data/cap_lerobot_v2.1 \
  --checkpoint "$PWD/.deploy/checkpoints/pi05_single_RTC"
```

RTC 的 `config_task.motion_reward` 默认启用 `cap_motion_v1`。服务器先校验客户端上传的完整回合与终止标签，再根据实际下发轨迹的周期末参考动作计算运动惩罚，最后合并 Jev 阶段奖励并写入 replay。Jev／人工仍决定最终成功，客户端终止奖励遵循 task_reward 固定分值与人工确认规则。

| 参数 | 初始值 |
| --- | --- |
| 速度软门槛／满惩罚门槛 | 0.6／1.0 rad/s |
| 加速度软门槛／满惩罚门槛 | 5／20 rad/s² |
| 速度／加速度权重 | 0.03／0.07 |
| 控制周期／归一化时长 | 0.05／20 秒 |

对各关节取 `clip((abs(value)-soft)/(full-soft), 0, 1)^2` 后求平均，得到 `Cv`、`Ca`。每步扣除 `0.05/20 * (0.03*Cv + 0.07*Ca)`；400 步最多扣 0.1，1200 步最多扣 0.3。指令速度由相邻参考动作与其单调时间戳差分计算，加速度由相邻速度及两个间隔的平均值计算。门槛属于奖励参数，不是设备安全限值；这版不改变执行速度、轨迹平滑约束、EXPO 编辑器损失或 Jev 判据。

只计算连续自主执行段：人工、保持、接管过渡和 reset hold 不扣分；模式 epoch 变化清空差分历史，25–75 ms 之外的采样间隔也断开历史并计入诊断。动作块更换不清空历史，块间跳变同样可受惩罚。成功样本仍由显式回合 outcome 标记；初始每步最大扣分为 0.00025，成功末帧仍高于恢复标记的 0.5 门槛，失败阶段奖励不会被误判成功。

Wandb 记录 `reward/velocity_penalty`、`reward/acceleration_penalty`、`reward/motion_penalty`（正数扣分量），以及 `motion/evaluated_steps`、`motion/invalid_intervals` 和指令速度／加速度峰值。服务器保存的 transition 元数据 `action_metadata.motion_reward` 包含奖励版本、扣分前终止任务奖励和分项代价。阶段奖励另按已有事件记录，不由运动代价推断。

首次启用此奖励需使用新 `EXPO_RUN_NAME`，保持 5999 SFT 起点；不要对旧奖励 run 使用 `--resume`。检查点目录分别写入 `motion_reward.json` 与 `task_reward.json`，恢复时严格比较运动和任务奖励配置，缺失或不一致时拒绝恢复，避免混合旧 replay 或不同奖励。新版 run 可以用相同奖励配置恢复。当前 300 条 SFT 数据没有进入在线 replay，因此这次不改写原始数据；若以后导入旧在线回合或更改奖励参数，需要另外重标 reward 并处理 critic 的兼容性。

离线 GPU 验证必须在五张卡确实空闲时执行，以下命令使用合成奖励且不连接机器人：

```bash
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
EXPO_SYNTHETIC_VALIDATION=1 bash scripts/single_franka/run_rtc.sh --offline_smoke_steps=2
```

CPU 契约检查（不加载完整模型）：

```bash
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src"
OPENPI_DATA_HOME=/mnt/data/users/zhaohuan/.cache/openpi JAX_PLATFORMS=cpu PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv/bin/python -m pytest tests/test_single_franka_rtc.py tests/test_deferred_rewards.py -q
```

客户端新入口和硬件前置步骤维护在 li-agent 的 `docs/quickstart/pi05-single-franka.md` 的“5999 权重与本地 RTC 的 EXPO 入口”。旧 7499 的 GPU 验证不适用于新权重；本地假设备控制节拍也不代表真实 ROS 轨迹跟踪通过。

同一 CPU 环境可执行 `python scripts/single_franka/check_rtc_shapes.py`，检查 5999 参数名称／形状及多候选推理和 RTC 损失的抽象图形状；该检查不加载权重数组、不替代 GPU 数值更新。

### Gello 接管回合上限

RTC 保持 20 Hz、50 步动作窗口。客户端自主执行和人工接管均为整回合最多 1200 步／60 秒，保持或恢复策略均不重置计时，B 可提前结束。任务配置使用 `auto_reset_steps=1200`，以 `max_episode_steps=1200` 限定接收长度；两个值纳入握手，两端须同步升级后重启。`run_rtc.sh` 当前默认 `replay_capacity=100000`，启动时拒绝不大于最长回合的容量，避免回合结束标注成功前覆盖自身数据。Jev 按 60 秒回合期限冻结历史，最多保留 30 个早期关键帧及最近 16 帧。

### 2026-11-18：5999 LoRA 与训练阶段计时

RTC 训练配置现在使用 `gemma_2b_lora`（rank 16）和 `gemma_300m_lora`（rank 32）。两个 Gemma 分支的非 LoRA 参数冻结；SigLIP、动作输入／输出投影、时间条件模块等 LLM 之外的参数全量训练。critic、独立视觉编码器、edit actor 仍按原方式训练。此训练范围对齐 Real-Time EXPO-FT 的 LoRA 配置；保留本任务 H=50、C=8、20 Hz、batch=64、UTD=20、K=40、VLA 16 专家＋48 在线成功样本，不代表复现论文全部超参数。

`freeze_pi05_encoder=True` 是候选推理的前缀共享选项，优化器真正使用的是 `model.get_freeze_filter()`；不能用这个字段判断 SigLIP 是否冻结。每次启动的 `trainable_parameters.json` 列出每个参数的路径、形状、dtype、训练状态及分组计数。

从原有完整 5999 SFT 参数加载时，保留全部基础权重，只初始化缺失的 LoRA；新 LoRA 的 B 因子为零，避免新增适配器直接引入随机动作修正。已有 LoRA checkpoint 的适配器不重新初始化。`checkpoints/vla_training.json` 固定训练结构，新配置须使用新 run，从所选 SFT 初始化；拒绝把原 full-FT RL run 当作 LoRA 续训点。原始 SFT 和历史 run 均保留。

`run_rtc.sh` 默认 `--learner_timing=staged`，阶段记录立即写入 run 根目录的 `phase_timing.jsonl`，同时打印 begin/end/error：

- `replay_insert`、`replay_disk_and_logs`：内存入库与磁盘／日志刷新。
- `batch_fetch_and_device_ready`、`batch_statistics`：采样、专家混采、等待设备输入就绪及统计。
- `critic.compile/execute`：图像增强、分片及整个 UTD critic 更新循环，包含 TD 目标的 VLA 动作采样。
- `vla.compile/execute`：VLA 成功行为监督更新。
- `edit_temperature.compile/execute`：edit actor 和温度更新。
- `publish_inference_weights`、`checkpoint_save_commit`：轮末推理权重发布、模型保存及 commit。
- `update_complete`：实际完成的调用序号、剩余额度和设备内存；`episode_updates_total` 是父区间总耗时。

首次遇到每种输入签名时单独 lower/compile，后续复用可执行程序；execute 通过 `jax.block_until_ready` 等待真实设备工作完成。编译阶段包含 tracing、lowering 和编译或缓存加载，不能将其再解释为纯编译器计算时间。阶段异常会即时留下 error；进程被强制终止时，最后的 begin 可定位尚未完成的工作。父区间与子阶段重叠，统计占比时不能重复相加。

`staged` 保留 RNG、数据路由、更新顺序及梯度次数，但在 critic／VLA／edit 三个 JIT 边界同步，可能改变跨阶段融合和运行耗时。需要合并图基线时，在同一启动命令末尾加 `--learner_timing=aggregate`，仍单独记录完整 learner 的 compile/execute；`off` 关闭同步计时。当前继续轮末等待，不改变采集／训练并行策略。

离线 GPU 验证入口为 `scripts/single_franka/validate_lora_update.py`：设置 `EXPO_VALIDATION_BUFFER` 为已保存的成功回放目录，用正常模型／任务配置及 `--offline_smoke_steps=3` 启动。它在环境连接之前加载真实回放，验证两支 LoRA、SigLIP、投影层实际更新、冻结 LLM 权重不变、更新计数正确，以及更新后 50×7 动作有限。报告和阶段日志写入独立验证 run，不保存正式训练 checkpoint。

### 自主成功筛选与冷启动（2026-11-18）

人工接管成功仍是任务成功，保留成功终端 reward 和所有真实 RL transitions；不将其改为失败或添加接管惩罚。服务器在上传后为整个回合写入 `episode_human_assisted`，并生成独立的 `vla_eligible`。只有无人工接管的成功回合中 `control_source=policy` 的步骤可进入在线 VLA 监督；完整 H=50 窗口内每步都须合格、不可跨终止、不使用末尾补齐。人工纠正段目前也不加入 VLA 监督。旧回放没有明确资格元数据时，不猜测为自主成功。恢复按环形时间顺序重建任务标签，并保留保守监督筛选。

Real-Time EXPO-FT 论文附录 VII-E 规定成功示教和成功在线回合用于 VLA BC；正文说明实验没有在线人工接管，并先 SFT 到约 30% 成功率、用示教初始化 replay。论文没有明确规定空成功池异常分支。官方 `BatchProcessor._sample_success_actor_batch` 在离线／在线混合模式下有回退到离线成功数据的路径；本任务专家不进入 RL replay。按本次实验选择，没有在线自主成功窗口时暂停 VLA 更新，避免反复训练已有 SFT 示教；具备合格窗口后恢复 16 专家＋48 在线成功的行为监督。该门控是本项目的训练策略，不宣称论文原文规定如此。critic 的 TD 目标仍需 VLA 前向，暂停 VLA 反向更新不会消除这部分耗时。

`checkpoints/vla_sampling.json` 的 version=2 固定筛选／缺数据策略（`skip_until_online_success`）。启用此版本使用新 `EXPO_RUN_NAME`，不直接续接缺少该契约或采用旧专家回退策略的 run。K=40、batch=64、UTD=20、轮末等待不变。阶段日志的 `batch_selection` 事件记录实际监督路由；跳过 VLA 时 `vla_updated=0`，VLA 优化器步数和学习率进度不前进。显式配置的专家文件损坏或缺失仍在启动时报错，不会静默忽略。

离线验证 `EXPO_VALIDATE_VLA_READINESS=1` 配合 `scripts/single_franka/validate_lora_update.py --offline_smoke_steps=5`，在真实回放的内存副本上注入已声明的资格场景，依次检查无专家时跳过 VLA、有专家但无在线成功时仍跳过 VLA、随后三次 16/48 混采以及实际梯度更新；源数据不改写，不连接机器人。

### 同一服务切换到纯 VLA 执行

沿用 `run_rtc.sh`、8102 RPC、EXPO 隧道及现有 `expo_client.py`，服务端加 `--rollout_mode=vla_only --rollout_episodes=1`，从配置的 RTC SFT 权重固定推理。每次只采样一个 VLA 动作块，不创建 critic／edit learner，不做 Q 筛选、训练更新或在线 replay 写入，也不加载独立专家池。初始化仍复用现有五卡布局与模型加载器。训练入口默认仍为 `--rollout_mode=train`。

```bash
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
export EXPO_RUN_NAME="rtc5999_vla_only_$(date +%Y%m%d_%H%M%S)"
bash scripts/single_franka/run_rtc.sh \
  --rollout_mode=vla_only --rollout_episodes=1
```

使用新 run，不加 `--resume`。客户端保持当前 RTC 配置、`--mode train --reward jev`；此处 `train` 是既有运动／评分协议，是否更新模型由服务端模式决定。客户端仍负责本地记录、停止和回合评分；服务端接收完整回合仅用于评价摘要，不写训练 replay。默认尝试一回合后确认消费并关闭连接，丢弃也计为一次尝试，不再自动开启下一回合。摘要写入该 run 的 `vla_rollout.json`。H=50、C=8、20 Hz 与轨迹执行后端不变。

准备提示中输入 `h` 加 Enter 可先回 Home，然后再次等待开始确认；直接按 Enter 从当前位置开始。开始及结束不会自动回 Home。回合结束先由客户端确认停止；服务端随后退出，现有客户端走原连接关闭清理流程。

仅验证 GPU 模型加载和离线单候选动作形状、不启动 RPC 或连接机器人时，另加 `--rollout_dry_run`。纯 VLA 模式不能与 `--resume`、`--offline_smoke_steps` 或 `--shadow_rpc` 混用。

### 本机 RTX 5090 纯 VLA 与原始 RTC

`run_rtc.sh` 的训练初始化依赖多卡、优化器和目标状态；本地单卡评估使用 `scripts/single_franka/run_local_vla.sh`。它复用已有 OpenPI Python 环境和 pi05_single_RTC checkpoint，直接加载 bfloat16 推理权重及随附 norm stats，使用已固定的 checkpoint runtime、单候选 VLA。默认 `--rtc original` 开启原始推理期 RTC：每次去噪通过 VJP 将预测拉向按来源时间对齐的旧动作，并使用全权重前缀、衰减重叠区和自由尾部的软掩码。训练期硬 prefix 仍为零；二者是独立机制。对外提供同一 RTC RPC，部署／控制客户端、Home 操作、轨迹后端、20 Hz、H=50、C=8、停止与评分流程均不变。没有 critic、edit、专家池、优化器、目标模型、训练更新或训练 replay。

本机启动推理服务：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_CHECKPOINT=/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC
bash scripts/single_franka/run_local_vla.sh --rtc original --rollout_episodes=1
```

默认 `EXPO_LOCAL_GPU=0`、`EXPO_LOCAL_PYTHON=/home/litchi/ZH/openpi/.venv/bin/python`，checkpoint 为 `/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC`，数据为 `/home/litchi/ZH/remote-2/datasets-pi05/cap_lerobot_v2.1`。可通过 `EXPO_LOCAL_CHECKPOINT`／`EXPO_LOCAL_DATASET`／`EXPO_LOCAL_GPU`／`EXPO_LOCAL_PYTHON` 显式覆盖。启动先用保存观测预热并测量 10 次推理，然后监听本机 `127.0.0.1:8102`。输出位于 `.deploy/local-vla/runs/<run>/`。

两端需使用包含 `rtc_guidance_protocol=1` 的新代码并重新启动；握手不支持时直接拒绝，避免静默使用普通异步推理。客户端连接本机服务，同一硬件驱动继续运行：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:8102 --mode train --reward jev
```

客户端直连本机，数据不经过 SSH 隧道或远端 29。准备提示输入 h 加 Enter 可回 Home；直接 Enter 从当前位置开始；完成或丢弃一次回合后退出，不自动回 Home。原有服务端训练入口保持不变。

只测试模型推理、测延迟并退出时：

```bash
bash scripts/single_franka/run_local_vla.sh --rtc original --rollout_dry_run --validate_rtc --benchmark_requests=10
```

`local_inference.json` 保存设备、checkpoint／norm 身份、加载时间和预热后延迟分布；`inference_timing.jsonl` 逐次记录 `warmup`／`benchmark`／`rollout` 的完整推理墙钟时间，包含输入处理、模型计算完成、输出转绝对关节和回传 CPU。`vla_rollout.json` 保存运行状态和回合摘要。实际控制端的完整请求延迟、丢头、拒收和跟踪信息继续由现有 Workbench 记录。

这项对照同时换用了 GPU 硬件和单卡推理运行时（全部推理权重 bfloat16；远端 EXPO 加载器保留部分浮点参数）。因此成功率变化不能单独归因于网络；应联合比较实际请求延迟、动作块年龄、丢头及控制状态。记录观测的离线耗时也不能替代真机链路测量。

原始 RTC 的参考来自最近已确认提交的轨迹及其完整模型动作。新观测的 50 个未来采样点按来源状态时间对齐；已提交区使用实际混合／限速后的参考，未提交的重叠尾部使用旧模型预测。延迟估计包含最近 10 次请求的最大耗时、来源观测年龄、当前块的剩余调度等待和提前提交时间。只约束真实七关节，参考动作先使用新观测状态做 delta 变换，再使用 checkpoint 的 norm stats 归一化。第一块无旧轨迹时正常采样；接管恢复清空参考。过时参考、超过前缀预算的回复和不支持协议的客户端均拒收。

`--rtc_guidance_beta=5` 是可调的初始引导上限；`--rtc disabled` 可做普通异步 VLA 对照。`--validate_rtc` 必须和离线模式同用，检查同噪声零掩码与原 sampler 一致，以及合成旧轨迹参考下的加权重叠误差，保存 `rtc_comparison.npz`。推理日志记录算法、是否引导、delay／overlap 步数，Workbench 记录对齐参考、掩码和实际输出。这里的原始 RTC 开关仅作用于本机纯 VLA 入口；远端 EXPO 训练／edit sampler 的行为不变。实现依据为 [RTC 原论文第 4 节](https://arxiv.org/html/2506.07339v1#S4)。


### 旧七维任务的本地完整 EXPO 推理与 29 四卡训练

启动脚本在加载模型前检查选中 GPU 的不可纠正 ECC、显存行重映射失败和恢复状态。默认排除物理 0 号卡，使用 `CUDA_VISIBLE_DEVICES=1,2,3,4`。

`scripts/single_franka/run_learner_4gpu.sh` 启用 `--external_actor`，四张卡均进入训练网格，采用两路数据并行、两路参数分片（`fsdp_devices=2`），每卡显存预算 `XLA_CLIENT_MEM_FRACTION=0.95`（不预分配），全局 batch=64、UTD=20、K=40。通用入口 `run_learner.sh` 默认也使用该四卡配置。分片减少每卡模型状态占用，但增加通信耗时。训练所需 VLA 前向／反向仍在 29 运行；实时动作生成、独立视觉编码器、edit actor 与目标 critic 候选评分全部在本机。推理保留 N=8、8 个编辑候选、H=50、C=8、20 Hz 和原始 RTC 的 VJP／软掩码。首次更新前仅采用第一个 VLA 候选，后续使用编辑与 Q 筛选。

机器人客户端连接本地 `8102`。本地 `single_franka.local_actor` 独立连接 29 的 learner，拦截推理请求，因此图像／动作请求不会逐次经过训练链路。回合完成或丢弃后，才将完整回合按原协议上传。learner 保留既有专家 16＋在线自主成功 48 的 VLA 采样门槛、critic／edit 在线样本、人工接管资格和运动奖励；成功窗口不足时仍可更新 critic／edit 并跳过 VLA。

权重在启动与每个回合的更新预算完成后下发；K=40 表示每 40 条 transition 获得一次 learner 更新，下一回合必须等待本地确认完整模型已安装和预热。传输包含 VLA 所有可训练参数（含 SigLIP／LoRA／投影）、独立编码器、edit actor 和用于候选评分的 target critic，省略固定 LLM 底座、优化器、目标 VLA 和温度状态。本地底座来自同一 pi05_single_RTC checkpoint，身份和 norm 契约必须一致。每叶片按形状／dtype／长度／SHA256 校验，消息最大 8 MiB；未变化参数可按已确认哈希复用。失败、断线、缺叶、版本倒退或运行身份变化均中止，运动期间禁止安装新版本。没有运行中断线重放或自动重连；启动前等待 learner 最长 600 秒。

当前仍在回合结束后等待训练预算及权重同步，不代表采集与训练持续重叠。首轮完整可训练策略约 2 GB，实际同步时间取决于链路；若 VLA 未更新，复用机制避免重复发送其大部分权重。启动先预热后再监听本地 8102，随后才启动部署客户端。权重版本与延迟分别写入本地 `policy_versions.jsonl` 和 `inference_timing.jsonl`，29 保留分阶段训练计时。Home、人工准备、接管和停止方式沿用已有客户端。

切换 checkpoint 后两端都需重启，并使用新 `EXPO_RUN_NAME`；checkpoint 身份和 norm 摘要不一致时拒绝连接。

在 29 启动：

```bash
ssh 29
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
nvidia-smi
export CUDA_VISIBLE_DEVICES=1,2,3,4
export EXPO_SFT_CHECKPOINT="$PWD/.deploy/checkpoints/pi05_single_RTC"
export XLA_CLIENT_MEM_FRACTION=0.95
export EXPO_RUN_NAME="rtc5999_local_actor_4gpu_$(date +%Y%m%d_%H%M%S)"
bash scripts/single_franka/run_learner_4gpu.sh --max_steps=60000 --checkpoint_interval=400
```

本机另开终端保持隧道；已有 `18102 → 29:8102` 隧道时直接复用：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18102:127.0.0.1:8102 29
```

本机启动策略服务，默认使用既有 OpenPI Python、pi05_single_RTC checkpoint 和数据：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_CHECKPOINT=/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC
bash scripts/single_franka/run_local_actor.sh --learner_uri ws://127.0.0.1:18102
```

确认日志出现本机 `127.0.0.1:8102` 监听后，运行原部署客户端：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:8102 --mode train --reward jev
```

本机不同时运行 `run_local_vla.sh` 或另一个占用 8102 的策略服务。停止部署客户端后退出本地 actor；连接关闭触发原有停止清理，再停止 learner 和隧道。训练从 pi05_single_RTC 建立新 run；恢复时使用相同 `EXPO_RUN_NAME` 加 `--resume`，原训练范围／奖励／专家契约检查照常生效。

### Franka＋Sharpa 的 29 维／30 Hz 训练契约

`run_sharpa_learner.sh`、`run_sharpa_actor.sh` 选择独立的 Sharpa profile，checkpoint 为 `cup_franka_10000`。物理动作是 7 个臂关节加 22 个手关节，频率 30 Hz；模型输入保留 checkpoint 的 58 维原始状态，再按字段契约选出 29 维并补齐内部 32 维。机械臂动作相对观测位置做 delta，手部命令保持绝对角度。H=50、执行窗口 8、batch=64、UTD=20；自主与接管回合均为最多 3600 周期，即 120 秒。

实时生成使用 checkpoint 训练过的 clean-prefix，长度 0～10；已承诺的前缀不参与动作编辑。编辑器使用生成结束后的新鲜观测，并将候选动作重新相对该观测归一化。超出前缀时效直接拒绝，不使用旧七维任务的 VJP 引导替代训练时的条件化。首次权重安装和后续回合间安装均预热全部前缀分支。编辑器和 critic 的动作输入为 8×29=232 维；critic 状态仍为补齐后的 32 维。

VLM 与动作专家使用 LoRA，SigLIP、投影及独立视觉编码器、critic、编辑器按既定策略全量更新。A、B 两份已确认成功的示教按原始采集时间合并，固定选择最新 20 条作为独立 VLA 专家池，不灌入 RL replay。VLA 仍要求专家 16＋在线自主成功 48；没有合格在线成功窗口时暂停 VLA，critic／编辑器继续更新。人工接管成功回合保留真实成功奖励，但不进入 VLA 自主监督。专家池变更需重启 learner 并使用新的 `EXPO_RUN_NAME`，运行中的池不会热更新，也不能直接恢复旧 50 条池的 run。

Sharpa 默认使用固定批次调度：`collection_episodes_per_batch=10`、`updates_per_batch=20`、`transitions_per_update=0`。连续 10 个保留并完成评分的回合使用同一版权重；成功、失败、模型主导且部分人工接管的回合均计数，丢弃回合不计数。每轮先将完整数据上传、落盘，前 9 轮不训练；第 10 轮停止后集中执行 20 次完整 learner 更新，再一次性同步新权重。每批对应 400 次 critic／独立编码器更新、20 次编辑器／温度更新，VLA 根据在线自主成功窗口决定是否更新，最多 20 次。样本来自全部现有 replay，专家池仍只用于 VLA。固定批次不赚取 K=40 的 transition 更新额度，也不把不足 10 轮的尾批自动训练。模型 checkpoint 独立按有效回合计数：`checkpoint_interval=0`、`checkpoint_episode_interval=20`，第 20、40、60…轮完成后保存，短回合和完整回合都只计一轮。每轮 replay 数据与日志仍落盘；正常训练结束时保存最终 checkpoint，learner 终端按 Enter 保留手动保存功能。恢复时用检查点内的已接受回合数延续周期。

学习器默认使用物理 GPU 3～6，四路参数分片；每个 critic minibatch 在宿主循环中完成并同步后再执行下一个。阶段日志分别记录数据准备、critic 各 minibatch、VLA、编辑器和温度的编译／执行耗时，并记录本批采集进度和更新次数。`Collection progress` 显示距离下一批训练还差几轮；零更新额度的回合不再输出 `episode_updates_total` 训练等待阶段。replay 容量须至少容纳一整批最大回合，默认 100000 步可容纳 10×3600 步。检查点固定批次参数、已接受回合数和剩余预算，恢复时不重新赚取额度；恢复尚未完成的训练预算先于新回合执行。更换回合时长、调度或批次大小需新建 run，旧 K 调度检查点不能直接恢复。模型实时推理在本机；采集和训练分阶段进行。

部署、手套／踏板前提和各终端的完整命令见机器人仓库的 [Sharpa RL 启动流程](/home/litchi/expo-ft/li-agent-mono/docs/quickstart/pi05-single-franka.md#cup_franka_10000-的-29-维30-hz-rl)。离线验证只证明模型和软件链路；不代表现场接管方向、手套映射、轨迹跟踪或视觉自动评分已通过验收。
