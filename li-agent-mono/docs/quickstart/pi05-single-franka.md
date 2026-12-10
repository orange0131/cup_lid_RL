# pi0.5 单左 FR3v2 部署

承接 `/home/litchi/ZH/deploy_pi0.5/rtc_inference_v21` 的 cap 任务。机器人调用与记录在 li-agent-mono 中运行；模型服务使用独立 OpenPI 环境，默认 checkpoint 为 `pi05_single_franka_cap_fullft_v1_20hz_b256` 实验 `junyu_junyu_cap_fullft_v1_20hz_b256_s42_run01_1022_200310` 的 7499 权重，完整路径维护在部署 JSON 中。先完成只读检查，再运行有限步数。

## 环境与资产

从仓库根目录运行。`expo-ft` 提供统一的 ROS 2 Humble、Python 3.12、Inspect、Policy、Workbench，以及双 FR3v2、O30i 和 Orbbec 驱动。GPU 模型服务独立运行。

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi install --locked -e expo-ft
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py check
```

`expo-ft` 在 Pixi 激活配置中固定 `ROS_DOMAIN_ID=43`，沿用原部署；`pixi run -e expo-ft` 和 `pixi shell -e expo-ft` 自动设置，无需手动 export。`check` 不连接设备或模型，检查 checkpoint 的 `params/`、七维 norm stats、v2.1 元数据、关节顺序和任务文本。它不加载模型，也不校验所有权重分片哈希。

部署参数位于 `lia-workbench/lia_workbench/experiments/expo-ft/config.single-left.json`，本体配置位于 `data/robots/franka_single.real.yaml`。默认使用原部署的机械臂身份、ROS 名称和相机尺寸：

| 来源／目标 | ROS 端点 | 数据 |
| --- | --- | --- |
| 左臂反馈 | `/left/franka/joint_states` | 七个 `left_fr3v2_joint*`，rad |
| 左臂命令 | `/left/left_arm_controller/follow_joint_trajectory` | 七维绝对关节目标 |
| 主相机 | `/cam0/color/image_raw` | 640×400 RGB/BGR |
| 左腕相机 | `/cam1/color/image_raw` | 848×530 RGB/BGR |

本体 `device_id` 使用实际机械臂的统一身份；与其他 Lia 调用方共用 `LIA_HOME` 和该身份。旧 RTC 客户端不遵守 Lia 设备锁，启动新控制循环前须退出它。

## 驱动与外部模型

客户端、机械臂、手和相机都在 `expo-ft` 中运行。先构建并检查，不连接硬件：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi install --locked -e expo-ft
pixi run --locked -e expo-ft expo-ros-build
pixi run --locked -e expo-ft expo-hardware-check
```

构建产物位于 `ros2/build/expo-ft` 与 `ros2/install/expo-ft`；下一次 `pixi run` 自动加载该环境的 overlay。检查会实际导入 ROS／相机／手模块并加载驱动动态库，不打开设备、不创建 ROS 节点。`libcanbus.so` 使用本机已有的 `/usr/local/lib/libcanbus.so`，也可用 `LINKER_HAND_CANBUS_PATH` 指定厂商库；USB 权限由宿主 udev 管理。

硬件配置在 `ros2/src/lia_bringup/config/expo_ft.yaml`，指定 EXPO 工位设备：双臂为 `172.16.0.3`／`172.16.0.2`，O30i 左／右适配器索引为 1／0，cam0 为网口 435Le `192.168.1.10:8090`，cam1／cam2 为 Gemini 305 `CV2C8610014C`／`CV2C8610010J`。双臂安装和 cam0 外参一并保留。左右手连接前仍需核实适配器索引，USB 重新枚举可能改变它。

确认左臂和相机没有被其他驱动占用后，使用下方 `expo-hardware` 启动工位。该入口只使用 `expo-ft` 的 ROS，启动会连接真机并激活轨迹控制器；它不发送任务轨迹。客户端不调用其他工位管理脚本，也不会在驱动缺失时自动回退。

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft expo-hardware
```

该入口默认 `active_arms:=left`，只连接左臂 `172.16.0.3`，启动左臂状态广播器和轨迹控制器，关节状态源也只包含左臂；右臂可离线，不连接或等待其反馈。`start_hands` 默认 false，双 O30i 驱动不启动，不连接或等待双手状态。工位描述中的双臂安装配置仍保留。三路相机、cam0 TF 和彩色图像去畸变照常启动；相机依次在 0／6／12 秒启动。第三路相机为 `/cam2/color/image_raw`，左臂 Policy 仍只消费上表两路图像与七维关节。

需要双臂工位时，确认两臂就绪后显式启动：

```bash
pixi run --locked -e expo-ft expo-hardware active_arms:=both
```

相机进程自动加载 `ros2/fastdds_camera.xml` 的 Fast DDS 配置，每个 DDS participant 的图像传输共享内存段为 128 MiB（134217728 字节）。修改后重新构建 `lia_bringup` 并重启工位生效；此配置不调整宿主 `/dev/shm` 总容量，也不修改 `orbbec_device_lock` 的访问权限。

如需启用双手，确认设备和适配器就绪后添加 `start_hands:=true`，默认只读且不写启动姿态。显式开放手部 ROS 命令时使用：

```bash
pixi run --locked -e expo-ft expo-hardware start_hands:=true hands_read_only:=false
```

命令端点沿用 `/cb_left_hand_control_cmd` 和 `/cb_right_hand_control_cmd`；驱动仍不自动写入启动姿态。工位启动后，在另一终端使用同一 `ROS_DOMAIN_ID` 执行下文 `probe`，检查真实反馈和新鲜图像。安装检查通过不代表机械臂控制、触觉或相机已经完成现场验收。Ctrl-C 关闭本次启动的驱动进程；停止状态仍需从设备确认。该入口不自动启动 move_group。

外部模型服务独立运行，不启动 ROS 硬件驱动。默认位于 `ws://127.0.0.1:8000`，配置模块为 `junyu_cap_300ep_config`，配置名为 `pi05_single_franka_cap_fullft_v1_20hz_b256`，归一化资产为 `cup_insert_v1_20hz_300ep`，horizon 为 50。服务已经加载匹配权重时保持运行；需要启动时在另一个终端执行：

```bash
cd /home/litchi/ZH/deploy_pi0.5/inference
./serve_policy_local.sh check
./serve_policy_local.sh
```

该脚本的默认 run 为 `junyu_cap_300ep_b256`、step 为 7499；`PI05_*` 环境变量可覆盖模型选择。若 8000 已被其他权重占用，先停止对应模型服务，再启动本服务。Policy 校验服务握手中的 checkpoint、模型配置、horizon、asset 和训练 prompt；若切换模型，须同时更新客户端与服务配置。跨机器模型服务需修改 JSON 的 `policy_uri`。

## 只读观测与推理

回到框架终端：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py probe --steps 3
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py dry-run --steps 3
```

`probe` 等待实际反馈与两路新鲜图像；`dry-run` 另取得有限 `50×7` 模型动作。两者均通过 Workbench 保存记录，不发送轨迹或保位命令。输入未就绪或服务契约不匹配时执行失败，不进入控制循环。`phase: finished` 说明检查完成，不等于真机运动或任务成功。

## 回到录制 Home

左臂驱动已启动后，可先执行独立回位；该命令会实际移动左臂。Home 不需要启动 policy server 或相机，也不检查模型资产，全程复用 `expo-ft` 环境和已启动的控制器。

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py home
```

默认使用部署目录的 `recorded_left_home.json`，目标为 `[0.401426, 0.488692, -0.453786, -2.129302, -1.274090, 2.321288, 1.727876] rad`，按 `left_fr3v2_joint1…7` 排列，沿用参考脚本的录制值。命令打印当前和目标位置，以 8 秒余弦关节插值提交整段轨迹；需先确认该关节空间路径无遮挡。它不会自动回位后开始推理，`run` 也不会隐式回位。

控制器报告成功后，还须收到更新的实测关节反馈，并满足 `max|q-Home| ≤ 0.02 rad` 才判定到位。命令打印实际移动量和到位残差，Workbench 独立记录停止确认；仅有 goal 成功而机械臂未到位，或反馈冻结时，仍会超时失败。Ctrl-C 仍请求停止并保持，不 deactivate 控制器。

Home 将同一组到位条件传给执行后端：默认位置误差不超过 `0.02 rad`、速度不超过 `0.02 rad/s`，轨迹结束后额外等待最多 `30 秒`。`--home-tolerance` 和 `--home-timeout` 同时作用于 streaming 的终点判定与 Home 的实测复核，不改变策略动作块的默认判定。

需要更慢的回位或不同目标时显式指定：

```bash
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py home \
  --home-duration 12 --home-tolerance 0.02 --home-timeout 30
```

`--home-file /absolute/path/home.json` 可替换目标文件，要求 `schema=mix_drinks/drag_teaching_home/v1`、`side=left` 和七维 `joint_position_rad`；若包含 `joint_names`，必须与上述顺序一致。硬限位和速度检查继续生效，超限不自动改写时长。Home 不使用 `--steps`、`--speed-scale` 或 `--execute-steps`。

## 有限步数运行

只读检查满足后，使用同一终端和配置执行：

```bash
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py run \
  --steps 200 --speed-scale 0.25 --execute-steps 12
```

该命令会 reset 本体、发送保位与实际运动目标，不再要求旧客户端的 `RUN` 交互。部署 JSON 默认选择 `execution_mode=timed_trajectory`，一次提交包含当前位姿和所选模型动作的多点轨迹，控制器负责块内执行；客户端在轨迹 60% 进度更新。200 是 20 Hz 监控周期数，包含等待首块的周期，不是实际完成的动作数。`execute_steps=12` 是每块选取的模型步数，`speed_scale=0.25` 拉伸模型时间轴；这时轨迹约为 `0.02 + 12×0.05/0.25 = 2.42` 秒。控制器接受、轨迹完成和任务成功分别判断。

监控循环周期续期本体控制会话，断续期后按 YAML 的 `hold_timeout_s`（默认 0.5 秒）请求保持并锁存故障；读取观测不续期。超出设备限位或最大速度时拒绝提交，不自动修改时间；需检查输入和显式调整 speed_scale。若需原有逐点执行，显式选择：

```bash
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py run \
  --execution-mode step --steps 200 --speed-scale 0.25 --execute-steps 12
```

Ctrl-C 请求 Workbench 取消，清理先调用本体 `stop()` 等待新反馈和保位结果，再关闭推理和本体。不会 deactivate 控制器或自动停止外部驱动／模型服务。停止确认失败与进程退出分别记录，不能把 `lost` 当成已停止；现场急停按工位的 Franka 操作流程执行。

## 记录与复核

记录位于 `$LIA_HOME/runs/`，命令退出会显示 Run ID 与 phase。观测、来源时间、动作、推理时延、丢头数量、陈旧块与包络拒收及停止确认分别保存。这里没有自动任务成功判据，杯盖放置结果需现场检查。

可另开只读历史服务：

```bash
pixi run --locked -e expo-ft workbench serve --port 8088
```

这只提供 HTTP API；需要前台时按 [Workbench quickstart](workbench.md) 构建 `lia-hub/web` 并传入 `--web-dir lia-hub/web/dist`。模型不再使用时，通过启动该模型服务的终端或服务管理入口停止；硬件驱动在 `expo-hardware` 终端使用 Ctrl-C 关闭。

## 27 上的 EXPO 通路

EXPO 服务端部署在 `ssh 27` 的 `/mnt/data/users/zhaohuan/workspace/code/expo-ft`。该通路使用 `expo_client.py`，与前文连接 8000 OpenPI 服务的 `deploy.py` 分开启动。reward 已选择 OpenRouter Jev，当前部署链路仍使用只读 shadow 验证。

服务器终端先确认五张 GPU 有足够空闲资源，然后启动有限验证：

```bash
ssh 27
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
nvidia-smi
export CUDA_VISIBLE_DEVICES=7,1,2,3,4
bash scripts/single_franka/run_shadow.sh
```

它加载真实 7499、用明确标记的合成 transition 做两步完整更新，再等待客户端。合成 reward 仅用于软件验证，不代表杯盖任务成功。看到 `EnvClient listening` 后，本地另开终端保持隧道：

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 127.0.0.1:18102:127.0.0.1:8102 27
```

本地第三个终端运行录制样本验证，不需要设备在线：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --uri ws://127.0.0.1:18102 --mode shadow \
  --recorded-shadow /home/litchi/ZH/remote-2/datasets-pi05/cap_lerobot_v2.1
```

现场只读验证先完成前文 `probe`，重启一轮服务器，然后去掉 `--recorded-shadow`，客户端的 `expo-ft` 环境自动设置 `ROS_DOMAIN_ID=43`。shadow 不创建运动客户端，拒绝 step，只记录观测和返回的 `50×7` 动作。两端验证完成后退出，隧道终端使用 Ctrl-C 关闭。服务器报告在 `.deploy/single-franka/runs/<Run>/`，客户端记录仍在 `$LIA_HOME/runs/`。

`--mode train` 缺少显式 reward 时拒绝启动。真机在线训练还需要验证 Jev 可用性、判据准确率并验收 20 Hz 时序；逐步 RPC 的网络往返必须纳入 50 ms 预算。数据采样率和模型配置为 20 Hz，不表示远程链路已达到该控制频率。服务环境、数据初始化边界和检查入口维护在 EXPO 仓库的 `docs/single_franka_li_agent.md`。

## Jev reward：离线生成与重放

成功标准为**杯盖对准目标杯口并稳定落座至少 1 秒，允许末端继续接触**。配置在 `data/rewards/single_franka_cap.jev.json`，当前为 `cap_jev_v3`：自动成功要求 outcome=success、phase=5，二者概率均至少为 0.8；通过门槛后给固定终端 +1，普通失败给 −0.5，本回合将目标杯碰倒给 −1（替代普通失败扣分）。证据不足仍为 unknown，进入人工复核；接口、采集或控制失败排除回合，不当作任务失败。

阶段事件为拿起 `+0.1`、搬到杯口 `+0.2`、空抓抬起 `−0.1`、意外掉落 `−0.3`，各每回合最多一次；事件发生概率至少为 0.8 才采用，通过后不乘概率。事件概率取非初始历史帧概率总和，回填时刻取累计概率首次达到门槛的确认帧。到杯口与掉落都要求更早已有拿起证据；正常在杯口落座不算掉落，后续重试成功不取消此前的空抓和掉落扣分。只拿起并搬到杯口但最终失败，任务总分为 −0.2；顺利完成为 +1.3，服务器另扣已有运动惩罚，不启用用时成本。

空抓要求看到抓取尝试后末端抬起，而杯盖明确留在原支撑面；仅接近、初始空手、遮挡及抓起后掉落均不能作为空抓证据。后来重试成功仍保留已发生的空抓扣分。该视觉事件在结束回合后的历史评分中判断，不是实时停止信号。

根目录 `.env` 保存 `OPENROUTER_API_KEY`，应保持文件权限 0600 且被 Git 忽略。完整请求、回复和密钥都不提交到 Git。从实际杯盖数据生成 20 秒请求：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft python tasks/test_jev/build_request.py
```

默认输出 `tasks/test_jev/example_request_long_t20.json`，为 episode 0 的 26 个时刻、52 张真实图片和七维关节。未把 SFT 的 next-state action 当成执行命令。需要更换样本时使用 `--episode`、`--at` 和 `--output`。

增加 `--send` 会从 `.env` 读取密钥并发一次真实请求；也可按用户指定协议重放：

```bash
set -a
source .env
set +a
curl --fail-with-body --max-time 60 \
  https://openrouter.ai/api/alpha/decisions \
  -H "Authorization: Bearer $OPENROUTER_API_KEY" \
  -H "Content-Type: application/json" \
  -H "TypeSafe-Danger-Zone-Images: true" \
  -H "TypeSafe-Danger-Zone-Long-Context: true" \
  --data-binary @tasks/test_jev/example_request_long_t20.json
```

先验证接口可用性，再用独立的成功、未落座、遮挡和失败样本校准结果。HTTP 403、超时、低置信和未知都不能当成失败奖励。原始响应与解析结论会另存为 `.response.json` 和 `.decision.json`；完整请求只生成不提交时不会调用外部服务。

在线接入参数是 `--mode train --reward jev --reward-settings data/rewards/single_franka_cap.jev.json`，仍需现场时序验收。该模式在创建本体前发送一次无图访问探测；若模型不可用，直接退出。开始回合前仍人工准备现场。独立线程按 10 Hz 读实际反馈，自主执行和 Gello 接管均为整回合最多 60 秒；到达对应时间或控制步上限后先确认停止，再冻结历史并等待一次评分。低置信或未知结果保留回合并等待人工复核；确定的落座结果只标记终端 transition 一次；里程碑按历史确认帧的来源时间回填对应 transition。两端都必须支持 `deferred_reward_protocol=1`，服务端金额与本地配置一致；旧服务端会在握手阶段被拒绝。每回合请求及结论保存在 Workbench Run 的 `reward/`，不把 API 返回时刻伪装成图像采集时刻。

图像格式与限制依据 [OpenRouter 多模态 Decisions](https://openrouter.ai/docs/guides/community/multimodal-decisions) 和 [TypeSafe Images](https://docs.typesafe.ai/images)。

## 5999 权重与本地 RTC 的 EXPO 入口

此入口使用与 `deploy.py` 相同的单左臂多点轨迹接口、最新观测／动作块和时延丢头机制。使用 `/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC` 的 5999 delta／RTC 权重；原 7499 入口继续保留。完整控制与动作语义契约见 Policy 包 README；这里仅列启动顺序。

先完成前文硬件只读检查，确认旧客户端已退出。服务端需先通过新权重的离线完整更新验证，现场还需验收动作跟踪、停止和 20 Hz 时序。不要以旧 7499 的验证结果替代新权重验收。

终端一，在 27 核对空闲 GPU 后设置实际卡号，再启动服务。默认需要一张推理卡和四张训练卡：

```bash
ssh 27
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
nvidia-smi
# CUDA_VISIBLE_DEVICES 必须设置为本次确认空闲的五张卡。
export CUDA_VISIBLE_DEVICES=7,1,2,3,4
export EXPO_SFT_CHECKPOINT="$PWD/.deploy/checkpoints/pi05_single_RTC"
export EXPO_DATASET="$HOME/workspace_old/data/cap_lerobot_v2.1"
unset EXPO_SYNTHETIC_VALIDATION
export EXPO_RUN_NAME="cap5999_reward_v3_$(date +%Y%m%d_%H%M%S)"
bash scripts/single_franka/run_rtc.sh --max_steps=32000 --checkpoint_interval=400
```

以上指令从 5999 SFT 权重建立新训练，不带 `--resume`，不加载旧 checkpoint 或旧 replay。

本地继续使用前文 `expo-hardware`、`deploy.py probe` 和独立 `deploy.py home`。EXPO 推理来自 27，不需要启动本机 8000 的 OpenPI 服务，也不要同时运行 `deploy.py run`。

终端二建立隧道并保持运行：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 18102:127.0.0.1:8102 27
```

终端三从本地工作区启动（会在人工准备回合后发送运动命令）：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:18102 --mode train --reward jev
```

自主执行和人工接管统一在 60 秒或 1200 步后确认停止并评分，B 可提前结束。完整回合按页上传，服务端回填阶段奖励后入 replay，再提示人工准备下一回合。动作回合不等待每一步跨网确认；本地仍记录动作与后续观测、来源时间、推理标识和丢头量，服务器记录实际控制间隔。网络断开、控制超时或人工选择丢弃时排除该回合。Ctrl-C 停止本次客户端；服务端退出后关闭隧道，硬件驱动按前文单独停止。

正式 EXPO 配置保持 `execution_mode=timed_trajectory`、`speed_scale=1`、20 Hz；π0.5 仍预测 50 步，但每次执行／重规划 8 步。当前单左本体 YAML 的 `left_arm.max_velocity=1.0 rad/s`，对应每个 50 ms 周期 0.05 rad 上限；Gello 仍受其输入配置 `max_target_velocity=0.8 rad/s` 限制，目标步幅保留 10% 余量，为 0.036 rad。该配置作用于使用此 YAML 的客户端，重启客户端后生效。减速 `deploy.py run --speed-scale 0.25` 的运行结果不能替代正式速度验收；速度超限仍拒绝提交，不自动放宽设备限制或改写时间尺度。

5999 RTC 配置中的 `policy.min_infer_interval_s=0.05` 将每次异步推理完成后的额外限频等待设为 50 ms，推理本身的耗时另计；它不改变机器人控制频率或 8 步执行窗口。

服务端 `cap_motion_v1` reward 在完整回合入库前增加自主动作的速度／加速度惩罚，Jev 与人工确认流程不变。初始软门槛为 0.6 rad/s 和 5 rad/s²，20 秒最多扣 0.1 分；具体计算与配置归属 EXPO 仓库 `docs/single_franka_li_agent.md`。首次启用须在服务器设置新 `EXPO_RUN_NAME`，不能用 `--resume` 混入旧奖励 replay；服务器的 `task_reward.json` 与 `motion_reward.json` 会分别检查恢复兼容性。两端更新后重新启动，客户端启动参数不变。奖励参数不替代执行层的速度、平滑性和停止保护。

Jev 高置信度结果自动采用。解析结果为 `unknown`（包括成功证据概率低于 0.8）时，已确认停止的回合保留在客户端内存，终端提示 `1 成功 / 2 失败 / 3 杯子倾倒 / 其他输入丢弃`，输入后按 Enter 提交；等待期间不发动作、不上传、不开始下一回合。提示前的输入清空，避免误用上一回合按键。人工成功给 +1，普通失败给 −0.5，杯子倾倒给 −1 并标记失败；阶段奖励仍只采用 Jev 达标且时序有效的证据。人工评分不属于动作接管，`is_hil` 保持原值。

原始 Jev 请求、响应及 `.decision.json` 保持不变；有效判定另存 `reward/episode-NNNN.resolution.json`，记录来源 `jev` 或 `human_review`、最终标签、原模型分值、请求 ID 和确认时间。Workbench 记录同一判定，上传的 transition 在 `action_metadata.reward_provenance` 中携带来源。RTC 握手携带完整 task_reward 配置，客户端和服务器须同步更新并重启；不匹配会在动作回合前拒绝连接。终端输出分项任务奖励，服务器另记录运动惩罚及最终 return。

人工选择其他输入（包括空行）后，RTC 在停止与线程清理成功后报告 `discarded`，清除待上传数据。服务器通过已有 `rtc_discard_ack` 确认丢弃，不插入 transition、不标注成功或失败、不增加已接受的控制步计数，再进入人工准备提示；不会自动移动机器人。控制故障、停止未确认、观测采集错误及 API 异常仍按错误中止，不进入人工复核。等待时 Ctrl-C 或连接断开会中止，未确认回合不会进入 replay。

在回合准备提示中输入 `h` 并回车，可保持 EXPO 连接并让左臂回到录制的 Home；默认轨迹时长 8 秒。该操作复用当前本体和上述 Home 到位检查，上一回合控制线程已退出，Home 动作仅记入 Workbench，不进入 RL replay 或 Jev 回合历史。确认回位路径无障碍后再输入 `h`，关节插值不提供避障。回位完成后仍停在准备提示，复位杯子和杯盖后直接按 Enter 才开始下一回合；输入 `q` 并回车退出客户端。不要同时另开 `deploy.py home` 争用本体。回位失败会停止并报错，不自动开始下一回合。此入口只需更新本地客户端；已经运行的旧客户端需重新启动才能加载。

EXPO 整段轨迹按输入关节状态的来源时间对齐动作，图像延迟只用于观测时效检查。保持 20 Hz 和 50 步模型窗口，但每个 RTC 执行块为 8 步；过期目标直接丢弃。正式配置 `refill_ratio=0.8`、`min_keep_steps=8`、`lead_time_s=0.05`。新 goal 用固定时间戳执行，开头复制旧轨迹接下来的 50 ms，包括这段内的旧插值节点；正常传输延迟内继续原曲线，之后才接入新预测。首次启动的这段为保持。准备或接受超时不会把预测整体向后平移；尚未发送时丢弃，已经发送但未及时确认时停止并排除回放。

交接段使用与 ROS 相同的三次 Hermite 插值，继承旧参考的位置和速度。`handoff_blend_steps=4` 表示从 200 ms 过渡开始尝试。8 步窗口内无法接上时，在剩余模型预测中搜索可达的未来点，保留该点原有时间，只提交连接曲线的前 8 步；后续预测的时间不顺延。反馈误差不触发 `measured_rebase` 重定位；实测跟踪偏差按配置的 `track_error`／`track_hold_s` 监控，位移和速度限制检查命令轨迹的接续与插值。交接保证命令位置和速度连续（C1）；没有增加加速度或 jerk 的硬上限，机械跟踪误差仍须真机验证。

局部超速目标在固定网格上有界修正，除节点速度外，解析检查样条在两点之间的速度极值，并用控制点包络检查关节限位。尾部平滑必要时使用更保守的逐点位移预算；过渡后的目标修正仍受 `max_velocity_correction_rad=0.05` 限制。自适应连接的目标时间与前段偏差单独记录；剩余预测仍不可达，或尾部修正超限时拒收。短窗口末点保留连接或模型的运动速度，之后另附 `handoff_blend_steps / control_hz` 秒的有界减速尾段；缺块时减速到零后保持，持续缺块仍会停止。补充时刻按模型窗口的 `refill_ratio` 计算，不包含重叠段或减速尾段；末速、尾段与计时的契约见 Policy 包说明。

回放直接采样已提交的同一条样条，保存周期末参考动作；原始模型动作保留在 `pi05_inference.output`。日志记录 `interpolation=cubic_hermite_overlap_v2`、`trajectory_start_at_monotonic_s`、`overlap_s`、`tracking_error_rad`、`handoff_velocity_rad_s`、`bridge_steps`，以及 `velocity_projection=bounded_cubic_v2`、`max_velocity_correction_rad`、`peak_velocity_rad_s` 和 `peak_acceleration_rad_s2`。`submitted_at_monotonic_s` 仍是实际发送时刻，与轨迹时间原点分别记录。这些调整用于 EXPO 来源时间对齐路径；修改后重启本地 EXPO 客户端即可，启动命令、服务器协议和 replay 格式不变，无需重编译或重启 ROS 硬件栈。

启动不要求另外采集一批新示教，但开始完整 EXPO 更新需要可采样的真实成功回合。5999 在线执行且 Jev 或人工复核确认杯盖落座后，会自动将该回合加入成功池。仅拿起／搬到杯口仍为失败回合；无成功样本时服务器显示 `Updates waiting for success_episode` 并继续采集。旧 SFT 数据只用于初始化输入，普通 Workbench `finished` 记录不自动导入 RL replay。

## 单臂执行后端选择

单臂实例 YAML 可分别设置 `arm_backend: trajectory`（模型及 Home）和
`teleop_backend: gello_impedance`（GELLO 遥操），这也是未配置时的默认值。
两者都可选择 `streaming_impedance`；GELLO 的串口输入、相对映射与踏板功能保持不变。
CLI 显式选项覆盖实验 JSON，再覆盖本体 YAML。后端在创建本体时确定，不在运动中改配置。

首次使用 streaming 需要更新 ROS 接口、控制器及配置，然后重启硬件进程：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft expo-ros-build
```

硬件仍按前文 `expo-hardware` 启动。客户端在取得设备锁后加载并切换到
`left_streaming_controller`，退出前确认保持并恢复原轨迹控制器。

独立遥操选择 streaming（相机和模型服务均不需要）：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME=/home/litchi/.lia
pixi run --locked -e expo-ft python -m lia_workbench.experiments.expo_gello \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --gello-settings lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json \
  --teleop-backend streaming_impedance --seconds 0
```

Streaming 遥操把 GELLO 相对映射后的机械臂位置作为目标，由 1 kHz 控制器连续生成受限参考，
并使用生成的参考速度进行阻抗跟踪。当前 `max_target_velocity=0.8` 配置保留 0.9 安全系数，
机械臂参考速度上限为 `0.72 rad/s`；实际跟随速度仍需通过反馈确认。
`joint_sensitivity` 改变角度映射倍率，不改变阻抗刚度。加速度、jerk 和参考跟踪误差的参数见
[控制器的 bounded-goal 契约](../../ros2/src/lia_franka_controllers/README.md#streaming-joint-impedance)。
更新后须重新构建 ROS 接口、控制器与配置，并重启硬件进程；旧控制器没有 `joint_goal` 接口时会拒绝遥操目标。

记录中的 `gello_target_unlimited` 和 `submitted_joint_goal` 是映射目标；
`reference_action` 的前七维是控制器生成的机械臂参考，
`metadata.arm_controller` 保存同一反馈样本的参考位置／速度、实测位置／速度、力矩、序号与来源时间。
手部仍沿用原有采样目标。跟踪保护比较生成参考与实测位置，GELLO 目标离当前位置较远本身不会触发错误。

模型部署选择 streaming，保留原轨迹时间及模型执行模式：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME=/home/litchi/.lia
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy.py run \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --execution-mode timed_trajectory --arm-backend streaming_impedance
```

独立 Home 同样支持 `deploy.py home --arm-backend streaming_impedance`。
EXPO 训练在前文已准备好的推理连接与 reward 配置下启动：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME=/home/litchi/.lia
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:18102 --mode train --reward jev \
  --gello-settings lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json \
  --arm-backend streaming_impedance --teleop-backend streaming_impedance
```

也可分别选择：模型 `trajectory` + 遥操 `streaming_impedance`，或模型
`streaming_impedance` + 遥操 `gello_impedance`。同用 streaming 时，接管仍先确认保持、
失效旧轨迹会话并更新控制身份，但不重复切换同一个 ROS 控制器。

streaming 控制器移植自 `6100469d`：1 kHz 阻抗循环从已施加参考位置向新目标线性过渡，
插值时长为接收间隔并限制在 1–20 ms；0.2 秒无命令进入保持，恢复需要新的控制身份。
GELLO 仍以 20 Hz 下发目标；模型的整段轨迹由本体按原单调时钟时间、原导数插值以 100 Hz
采样发送，再由底层过渡。100 Hz 是非实时 ROS 定时器的目标频率，不是硬实时保证；底层插值会引入跟踪滞后。
`accepted` 表示本体已接纳轨迹且控制器已确认首个采样目标，不表示控制器缓存了整段轨迹；
`succeeded` 还要求末点参考一致、实测误差小于 0.005 rad 且速度不超过 0.02 rad/s。
采样器不会续期本体控制租期，停止、反馈失效或接管会撤销待发送采样。

streaming profile 使用同事的 K/D，现有 GELLO profile 保持原值；因此首次比较是整个后端的比较。
它缓和目标阶跃，但不保证速度／加速度连续。真机抖动改善应在同一输入轨迹下，结合
`~/stream_state` 的参考、实测位置／速度和命令序号评估。

## 独立左 GELLO 遥操

此入口默认采用上游 GELLO FR3 的关节阻抗控制律：20 Hz 连续发送位置目标，机械臂侧 1 kHz 计算位置误差与实测速度阻尼，不通过短 FJT 轨迹更新目标。首次使用或更新控制器后，先构建并重启硬件栈：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft expo-ros-build
```

关闭 EXPO 客户端、原 GELLO GUI 和只读串口／踏板检查程序，保留唯一的 li-agent 硬件进程。硬件尚未运行时，在终端 A 启动：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME=/home/litchi/.lia
pixi run --locked -e expo-ft expo-hardware
```

终端 B 使用同一运行目录：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME=/home/litchi/.lia
pixi run --locked -e expo-ft python -m lia_workbench.experiments.expo_gello \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --gello-settings lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json \
  --seconds 0
```

松开全部踏板后按 Enter 准备，初始保持当前姿态，不自动回 Home。踩下 A 开始遥操，再次踩下 A 进入保持；松开 A 不改变模式，长按也不重复切换。B 停止并退出；C 不恢复策略。也可用 Ctrl+C 结束。`--seconds 0` 不限制总运行时间，持续到手动停止或异常退出；省略时默认 60 秒，也可指定其他正数秒数。不限时模式仍检查输入时效、目标回执、跟踪误差和控制周期。每次退出都请求确认停止；未确认会报错，不报告成功。

此入口保留 20 Hz 相对映射、标定、限位及每周期位移限制，使用仅关节模式，不订阅相机，cam0、cam1 离线也可遥操；EXPO 策略运行仍要求配置中的相机就绪。默认准备后在同一设备锁内严格切换到 `left_gello_controller`，以机械臂当前位置开始保持；A 接管时建立相对锚点，不自动对齐 GELLO 的绝对姿态。目标仅包含七个位置，不从短轨迹生成期望速度。控制器参数和上游来源见控制器包说明。每个目标需在 100 ms 内得到实时循环回执；输入或反馈失效中止。控制器连续 0.2 秒无新目标会锁定当前实测位置保持，应用层租期独立生效。退出先确认保持，再恢复 `left_arm_controller`；停止未确认时保留阻抗控制器，不自动切换。

无需模型服务、27 服务器、SSH 隧道或 Jev；记录保存在 Workbench Run，不评分、不写入 EXPO replay。`joint_target_submitted` 和 `joint_target_applied` 区分下发与实时循环采用，回执不代表已到位。EXPO 训练的人工接管使用同一阻抗目标流，策略阶段使用轨迹会话。独立遥操与训练中的切换流程分别进行真机验收。

## 左 GELLO 与 ABC 踏板接管

此功能需显式传入 `--gello-settings`。关闭原 Gello GUI 及其机械臂控制程序，保持当前 li-agent 硬件栈为唯一机械臂驱动。适配器仅读取左 Gello，使用其现有标定；不启动原 GUI、右 Gello 或另一套 ROS 控制器。准备回合前松开全部踏板。启动连接须连续 0.3 秒获得新鲜输入；按 Enter 准备回合时若 Gello 已锁存通信故障，仅在开始动作前关闭旧读取器并重连一次，最多等待配置中的 5 秒，通过稳定性检查后再次确认踏板全部松开。持续故障仍拒绝开始；运行中失联直接中止，不自动重连或恢复运动。

先检查踏板。当前设备由 root/input 拥有，可仅为当前账号授予读取权限，无需以 root 运行客户端；拔插或重启后可能需要重新授权：

```bash
cd /home/litchi/expo-ft/li-agent-mono
sudo setfacl -m u:"$(id -un)":r /dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd
pixi run --locked -e expo-ft python -m lia_robots.teleop.gello --seconds 30
```

依次踩下并松开左、中、右踏板。应分别看到 `code=30`、`code=48`、`code=46`，每个都有 `pressed` 和 `released`。该检查独占踏板输入，不连接机械臂。若码值不同，先改 `lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json`；模板 `gello.example.json` 的空码值不能直接启动。

随后同时检查左 Gello 输入（仍不连接机械臂）：

```bash
pixi run --locked -e expo-ft python -m lia_robots.teleop.gello \
  --settings lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json \
  --seconds 15
```

确认关节读数随左 Gello 变化且无超时后，按前文启动硬件、27 服务器与 SSH 隧道。服务器需加载支持 `human_assisted` 和人工步数统计的版本；更新文件不会改变已经运行的 Python 进程，下一次正常重启训练时生效。客户端使用：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME=/home/litchi/.lia
export NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:18102 \
  --mode train --reward jev \
  --gello-settings lia-workbench/lia_workbench/experiments/expo-ft/gello.local.json
```

继续使用已经验证可访问 Jev 的代理配置。上述命令保留当前代理环境。传入 `--gello-settings` 时自动选择 `expo_intervention` 本体：默认策略阶段使用 `left_arm_controller` 的完整轨迹，人工阶段使用独立遥操相同的 `left_gello_controller` 连续位置目标与 1 kHz 阻抗控制。更新后重新启动本地 EXPO 客户端加载；当前已支持该阻抗控制器的硬件栈和训练服务器协议可继续使用。

| 踏板 | 回合中的行为 |
| --- | --- |
| 左 A，踩下 | 在遥操与保持之间切换；从策略或保持进入遥操时，先确认保持，再以当前位置建立锚点，左 Gello 相对运动控制左臂 |
| 左 A，松开或持续按住 | 保持已选择的模式，不重复切换；进入遥操后松脚仍可控制，需再次踩 A 才保持 |
| 中 B，按下 | 保持后结束回合；发生过人工接管时先选择保留或丢弃，保留后交由 Jev／人工复核评分；不表示成功 |
| 右 C，按下 | A 已松开且处于 `hold` 时恢复策略，重新采集观测推理；提前踩 C 不排队执行 |

保持阶段会打印 `EXPO 控制模式：hold`，遥操阶段打印 `EXPO 控制模式：human`，恢复策略确认后打印 `EXPO 控制模式：policy`。从策略接管时先提交一次保持并确认静止，再异步严格切换到阻抗控制器，确认实时目标后建立相对锚点；人工动作不再转成短 FJT 轨迹。按 C 时在保持姿态下切回轨迹控制器，重新创建轨迹会话并采集新观测推理，不重放接管前的预测。切换期间主循环继续 20 Hz 采样并记录保持参考；恢复等待仍用服务器已有的 `acquiring` 来源标记，另存 `control_transition`。切换确认期间再次踩 A 会切换待确认的目标模式。

B 在回合开始不足 32 步时等待至至少 1.6 秒，满足奖励历史长度；自主执行和接管都从本回合原始起点计算总上限 60 秒／1200 步，再踩 A 保持或按 C 恢复策略都不重置计时。下一回合同样使用 60 秒上限。回合之间继续用 `h` 回 Home，准备好后 Enter 开始；准备新回合或 Home 时先确认保持，再恢复轨迹控制器。B 在此入口不承担原 Gello GUI 的 Home 功能。

发生过 GELLO 接管的回合，在 B 结束或到达时限并确认停止后，先冻结奖励观测，再提示 `1 保留并评分 / 2 丢弃`。选择 1 后继续 Jev 自动判定和低置信度人工复核；保留不等于成功，评分确认前不能进入 replay。选择 2 不请求 Jev 评分，整回合从 replay 排除，随后可输入 `h` 并回车申请回 Home，或直接回车保持当前位置。Home 在服务器确认丢弃且上一回合线程退出后的下一次准备流程执行，完成后仍需 Enter 才开始新回合；Home 轨迹不进入该回合数据。停止或清理失败时不执行 Home。未发生人工接管的回合不弹出保留选择。

Workbench 保留原始记录和 `expo_episode_retention` 决定用于排查；“丢弃”不删除本地历史文件。被保留的回放行另记 `action_metadata.episode_retention`，与成功／失败的 `reward_provenance` 分开。此流程更新后重启本地 EXPO 客户端即可，服务器沿用现有丢弃确认协议。

接管保留设备独占、限位与每周期位移约束、反馈检查和 20 Hz 记录。切换请求立即失效旧轨迹会话，期间拒绝两路新运动命令，已替换 goal 的迟到取消结果不会影响当前控制器。切换被拒绝、超时、目标未获回执、踏板丢事件、输入过期、Gello 断开或保持未确认都会中止并排除回放；回合结束时仍有未确认目标或切换也排除。人工回放动作是提交的阻抗位置目标，`execution_mode=gello_impedance`、`action_source=submitted_joint_target`，不伪装成 FJT 轨迹参考。人工动作带 `is_hil=true`，回合带 `human_assisted=true`；服务器分别记录 `intervention/assisted_success` 和 `intervention/policy_only_success`，原 `training/success` 仍含全部已接受回合。人工完成且经评分确认的成功回合可进入现有成功池。首次实物使用仍需验收 A 单击切换、松脚后持续遥操、保持、相对运动方向和恢复策略的衔接；模拟测试不代表真机已通过。

本地配置 `episode_steps=1200`、`assisted_episode_steps=1200` 与服务器握手中的两个回合上限须一致；两端都需重启加载此契约，旧进程会因不匹配拒绝连接。`run_rtc.sh` 默认 replay 容量为 100000 步，能够覆盖当前采集计划。保持 π0.5 的 50 步预测、20 Hz 控制和 8 步执行／重规划窗口。Jev 的 `max_early_frames=30` 允许 60 秒回合保留 0、2、…、58 秒关键帧和 58.5、58.6、…、60 秒连续帧，共 46 个时刻、双视角 92 张图；回合较短时按实际结束时刻采样。请求 JSON 上限维持 30 MiB，图像解码预算为 40 MiB。


### 本机纯 VLA 与原始 RTC

本机默认使用 `/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC` 及其配套 norm stats；这套约 6000 步权重的元数据标注 `checkpoint 5999`，客户端使用 `config.rtc5999.json`。硬件启动、probe、Home 和人工准备沿用前文。先在本机启动推理服务；默认开启原始 RTC 的 VJP 去噪引导与软掩码，H=50、C=8、20 Hz：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_CHECKPOINT=/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC
bash scripts/single_franka/run_local_vla.sh --rtc original --rollout_episodes=1
```

另一终端连接本机 8102，无需 SSH 隧道：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:8102 --mode train --reward jev
```

两端都需升级并重启：原始 RTC 使用独立协议确认，旧客户端会被拒绝。第一块正常生成，后续根据来源时间对齐旧轨迹并引导生成；人工接管恢复清空历史。一次回合结束后退出，Home 仍由人工触发。服务端可用 `--rtc disabled` 进行对照；远端 EXPO 训练入口保持现有配置。

开启原始 RTC 时，客户端等待上一块轨迹被本体确认接纳，再按补充时刻提前发起下一次推理；提前量使用最近推理耗时的滚动最大值加 50 ms 余量。推理和等待采用期间，控制循环继续以 20 Hz 执行当前轨迹，每次仅保留一份待采用结果。超过约束前缀时效的结果仍会拒收，并用新观测重试。`pi05_rtc_schedule` 记录请求时的耗时预算和补充时刻；`rtc_reference_stale_rejected` 记录参考身份、源状态年龄及约束前缀时长。本机纯 VLA 和本地完整 EXPO 推理共用此调度，修改客户端代码后需重新启动客户端进程。

只做离线验证、不连接设备时：

```bash
cd /home/litchi/expo-ft/expo-ft
bash scripts/single_franka/run_local_vla.sh \
  --rtc original --rollout_dry_run --validate_rtc --benchmark_requests=10
```


### 本地完整 EXPO 推理，29 四卡训练

启动入口会在模型加载前检查选中的 GPU，发现不可纠正 ECC、显存行重映射失败或需恢复的状态时提前退出。默认排除物理 0 号卡，使用 1/2/3/4 四张健康卡；四卡均用于训练，采用两路数据并行、两路参数分片，每卡显存预算为 95%，全局 batch=64、UTD=20、K=40。分片减少每卡模型状态占用，但增加通信耗时。

两端使用配套的新代码和 `pi05_single_RTC`（checkpoint 5999）权重。切换 checkpoint 后两端都需重启，使用新 `EXPO_RUN_NAME`，不加 `--resume`；checkpoint 身份和 norm 摘要不一致时拒绝连接。硬件启动、probe、Home 沿用前文。本机推理包含 VLA、edit、critic 候选评分和 RTC；训练计算在 29 的四张卡上完成。回合结束后上传，按 K=40（每 40 条 transition 获得一次 learner 更新）完成训练预算，再接收完整新策略，之后人工准备下一回合。

终端一，在 29 确认 1/2/3/4 四张卡可用后启动 learner：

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

终端二，本机保持隧道；已有 `18102 → 29:8102` 隧道时直接复用：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18102:127.0.0.1:8102 29
```

终端三，本机启动完整策略服务：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_CHECKPOINT=/home/litchi/ZH/remote-2/checkpoints/pi05_single_RTC
bash scripts/single_franka/run_local_actor.sh --learner_uri ws://127.0.0.1:18102
```

首次策略约 2 GB，先完成接收、校验和 GPU 预热。等本机日志出现 `EnvClient listening ... 127.0.0.1:8102` 后，终端四运行部署客户端：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.rtc5999.json \
  --uri ws://127.0.0.1:8102 --mode train --reward jev
```

客户端直连本机 8102；18102 仅供本地 actor 连接 learner。该流程不同时启动纯 VLA 服务或另一个占用 8102 的进程。Home 仍由准备提示显式触发。策略运行期间不会切换权重；连接失败不会重放动作。依次停止部署客户端、本地 actor、learner 和隧道。

### 单左 Franka＋Sharpa：cap_franka_15000 纯模型部署

此入口使用 `/home/litchi/下载/cap_franka_15000` 的 `checkpoint 14999`，控制左臂 7 关节及左 Sharpa 22 关节。模型按训练契约使用 30 Hz，返回 `50×29` 绝对 rad 目标；速度倍率 1、执行窗口 8 步、衔接 4 步、补充比例 0.8、最小推理间隔 0.05 秒和两路相机配置沿用原配置。1800 个控制周期保持原有 60 秒运行上限。此入口不连接 learner、不使用 edit、不执行自动 Home。

补充判定时刻为窗口起点后的 `8 / 30 × 0.8 ≈ 0.213 秒`，主循环在下一个控制周期采用可用的新块，通常约 0.233 秒；不会等待重叠段和停止保护结束。8 步窗口末端保留预测速度，之后附 4 个控制周期、约 0.133 秒的有界减速尾段。缺块时执行这段停止保护，正常接续时提前替换。更新后只需重新运行客户端，现有模型服务和 ROS 硬件栈可以继续运行。

本机模型服务：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_CHECKPOINT=/home/litchi/下载/cap_franka_15000
bash scripts/single_franka/run_sharpa_model.sh --host=127.0.0.1 --port=8000
```

机械臂及相机已启动时复用现有服务。同一 USB 相机不能由旧采集容器和本入口同时打开；若旧 `cup-sharpa-teleop-cameras-1` 容器仍在运行，先释放其相机：

```bash
docker stop --timeout 10 cup-sharpa-teleop-cameras-1
```

相机序列号 `CV2C8610014C` 在旧容器中可能叫 `/cam2`，本部署仍按配置映射为 `/cam1`。设备被占用时驱动可能反复报告 `uvc_open failed (-6)`，随后客户端等待 `/cam1/color/image_raw` 超时；保持原序列号和话题，释放占用后当前驱动会重试连接。

需要重新启动硬件服务时，在另一终端禁用旧 O30 手部启动项：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft expo-hardware start_hands:=false active_arms:=left
```

另一个终端启动左 Sharpa。序列号来自本次 Sharpa 数据采集配置；命令看门狗使用既有本体的 0.5 秒保持超时。当前模型只使用 RGB 和关节位置，显式关闭触觉初始化及发布，其他驱动参数使用原默认值。已有同一只手的驱动时直接复用，确认其话题和看门狗参数一致：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft ros2 run sharpa_driver sharpa_driver --ros-args \
  -p hand_side:=left -p serial:=C5549534C555 \
  -p publish_tactile:=false -p stop_on_command_timeout_s:=0.5
```

`publish_tactile=false` 会传递为 SDK 的 `enable_tactile=false`，关节反馈和位置命令继续工作。触觉开启时，SDK 还需绑定手部配置的触觉接收 IP；若该 IP 不属于本机网卡，会出现 `bind() failed: Cannot assign requested address` 并使手部启动失败。

0.5 秒命令看门狗停机后，驱动收到停机之后带新鲜 ROS 时间戳的有效关节目标，会先用当前实测手姿覆盖设备旧目标、恢复并确认电机使能，再执行新目标；速度／电流系数和看门狗时长不变。驱动更新后须在 Sharpa 终端按 `Ctrl+C`，再使用上面的原命令重启该驱动。模型、机械臂和相机服务继续复用。旧的、无时间戳或非有限目标不能触发恢复，恢复失败保持停机；驱动不会在后台自动使能。

`expo-ft` 已声明 Sharpa SDK 依赖。新建环境或重新构建 ROS overlay 后，单独构建手部驱动即可，不需要重编机械臂控制器：

```bash
pixi run --locked -e expo-ft colcon --log-base ros2/log/expo-ft build \
  --base-paths ros2/src/vendor/sharpa_driver --packages-select sharpa_driver \
  --build-base ros2/build/expo-ft --install-base ros2/install/expo-ft --symlink-install
```

部署客户端使用独立配置 `config.sharpa15000.json`。以下命令均从 Li-agent 仓库根目录运行：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
# 只校验 checkpoint、29 维关节契约和本体装配，不连接设备。
pixi run --locked -e expo-ft python lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py check
# 只读机械臂、手部和相机，再调用模型三次；不申请控制权或发送运动命令。
pixi run --locked -e expo-ft python lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py dry-run --steps 3
# 当手姿仍为全张开、与模型起始手姿差别较大时，先保持机械臂位置并缓慢准备手姿。
pixi run --locked -e expo-ft python lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py prepare-hand
# 驱动机械臂和手部，最多运行 60 秒。
pixi run --locked -e expo-ft python lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py run
```

还可使用 `probe --steps 3` 只读设备、不连接模型。`run` 从当前实测姿态开始，场景和手姿应先人工准备。停止部署客户端时请求机械臂与手部共同保持，之后再停止手部驱动和机械臂／相机服务。未确认停止会显式报错。手部命令由同一条 29 维轨迹按与机械臂相同的时间原点采样；设备本身的跟踪延迟仍需现场验证。

`prepare-hand` 是会移动手部的独立准备动作：从当前图像和实测状态调用模型一次，取第一步的 22 个手部目标，校验训练包络和设备限位；机械臂七维保持开始时的实测位置。复用 Home 的余弦轨迹、到位确认、控制租期及共同停止，时长至少 1 秒，并按原设备速度上限计算所需时长。准备结束后退出，再显式执行 `run`；如还需回左臂 Home，按 `home` → `prepare-hand` → `run` 的顺序执行。速度倍率、1 rad/s 设备限速、8 步执行窗口、4 步起始衔接候选及 30 秒首块超时均保持原值。30 Hz 下起始候选为 133 ms，必要时按上述可达性规则延长连接。

同一训练配置的 `cup_franka_10000` 使用独立的 `config.sharpa10000.json`，单轮执行上限为 `3600` 个控制周期，按 `30 Hz` 对应 `120 秒`；该时长从进入执行循环开始计算，不包含启动准备时间。模型服务设置 `EXPO_LOCAL_CHECKPOINT=/home/litchi/expo-ft/cup_franka_10000` 后，客户端所有子命令附加 `--config lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.json`，保证两端 checkpoint 身份一致。`--steps` 可显式覆盖本次执行的周期数。

手部禁能后若出现小幅限位外角度，普通 `run` 会在启动持位检查时报 `joint positions outside bounds`。
可在同一次模型运行中显式启用启动恢复，避免单独恢复后再次等待导致手部看门狗禁能：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py run \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.json \
  --recover-hand
```

此选项只用于 `run`，先请求机械臂保持，再将越界手关节纠正到原限位内侧 `0.01 rad`；
单次目标纠正不超过 `0.03 rad`，更低的工位速度设置会进一步收紧该范围。
例如 `left_thumb_CMC_AA=-0.36143 rad` 对应恢复目标 `-0.3391 rad`，目标变化约 `1.28°`。
必须有新鲜、静止的反馈，并由两帧不同来源时间的限位内实测位置确认恢复，才能进入模型执行。
持位确认期间在原有最多 `2 秒` 的预算内以 `30 Hz` 续发同一个恢复目标，使 `0.5 秒` 看门狗保持有效而不提前
中断设备插值。确认完成、反馈陈旧、确认超时或再次请求停止时取消续发；不会在部署结束后后台使能手部。
恢复超时信息包含受限关节、实测及目标角度、最大位置误差／速度、反馈年龄和发送次数，便于区分跟踪未到位和反馈问题。
失败不继续执行模型，较大越界仍需检查零位、外力或设备状态。
普通 `run`、`prepare-hand` 的限位检查和 `0.5 秒` 驱动看门狗不变；无需重编或重启驱动即可使用此客户端选项。

需要在模型生成时继承上一段已承诺动作，先退出正在运行的部署客户端，再在模型服务终端按 Ctrl-C，使用显式前缀模式启动：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_CHECKPOINT=/home/litchi/expo-ft/cup_franka_10000
bash scripts/single_franka/run_sharpa_model.sh \
  --host=127.0.0.1 --port=8000 --rtc-prefix
```

等待 `SHARPA_MODEL_READY` 和监听日志；服务会先预热 0～10 步前缀分支。配套 Sharpa 客户端从握手自动启用条件化，不需要修改 JSON 中的控制参数。已准备好的机械臂／手部与相机服务继续复用，客户端另开终端启动：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py run \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.json
```

需要重新准备时，分别将 `run` 换成 `home`、`prepare-hand`，完成后再启动 `run`。前缀长度按观测年龄、推理预算及采用时刻计算，限制在 checkpoint 训练过的 1～10 步；首块为零前缀。模型生成与客户端接续共同校验来源和时效，过期前缀拒收。30 Hz、8 步执行窗口、1 rad/s 限速和控制器增益保持原配置；软件与离线模型检查不能代替真机跟踪验收。

准备阶段保持只读观测连接到控制阶段结束，避免推理后立即销毁并重建 ROS 参与者。若控制器查询响应超时，可单独只读检查服务：

```bash
pixi run --locked -e expo-ft ros2 control list_controllers -c /left/controller_manager
```

应能看到 `left_arm_controller` 和 `left_streaming_controller`。查询不切换控制器；服务响应异常与动作衔接拒收是不同阶段的错误。

`dry-run` 只证明观测和推理可用，不证明动作块能与当前姿态完成衔接。模型持续返回但动作反复被拒收时，首块超时报错会附带最近拒收原因、受限关节及所需／允许速度；`velocity_alignment_rejected` 表示剩余预测中仍未找到满足约束的连接，不应通过增加等待时间解决。到位失败仍按原位置／速度容差判断；新增 `static_bias_joints`、控制器参考误差和力矩诊断见本体包执行语义。

需要先回 Home 时，在模型执行客户端退出后单独运行：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/deploy_sharpa.py home
```

Home 从 `recorded_left_sharpa_home.json` 读取操作者指定的左臂七维 rad 目标：
`[0.077267677, 0.638628066, -0.579041183, -1.976946950, 0.110427767, 2.317985058, 1.204886079]`。
独立 Home 只连接和控制机械臂七关节，使用同一工位的 streaming 后端和物理设备锁。
手部继续由其现有驱动管理；Home 不发送手部命令、不使能手部，也不要求手部反馈。
因此手部禁能后的角度变化不会阻塞机械臂回位。Home 不加载 checkpoint、不连接模型服务、不等待相机。
回位沿用 8 秒余弦轨迹、0.02 rad 位置容差及 30 秒额外到位等待，设备限位和速度限制仍生效，超限拒绝且不自动延长轨迹。
完成后打印 `Home 到位` 并确认机械臂保持；取消、失败或超时同样请求机械臂保持。
`run` 和 `prepare-hand` 继续连接完整的 29 维装配并检查手部限位；Home 成功只证明机械臂回位，
不代表手部已恢复到可部署状态。`run` 不自动回位，需要时先单独执行 `home`。
可用 `--home-file <路径>` 指定另一份左臂目标，或用 `--home-duration <秒>`、`--home-tolerance <rad>`、`--home-timeout <秒>` 显式覆盖回位参数。

### 左 GELLO＋Manus 独立臂手遥操

此入口使用左 GELLO 相对运动控制 Franka、左 Manus 的 V4 重定向目标控制 Sharpa，29 维、30 Hz。无需 checkpoint、模型服务、学习器、SSH 隧道或奖励 API，不写入 EXPO replay。保持 li-agent 工位为唯一驱动，先退出 EXPO／部署客户端、旧 GELLO GUI 和只读输入检测程序；已运行的机械臂、相机及 Sharpa 驱动直接复用。

工位未运行时，在本机终端一启动机械臂和相机：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft expo-hardware start_hands:=false active_arms:=left
```

本机终端二启动左 Sharpa，已有该驱动时跳过：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft ros2 run sharpa_driver sharpa_driver --ros-args \
  -p hand_side:=left -p serial:=C5549534C555 \
  -p publish_tactile:=false -p stop_on_command_timeout_s:=0.5
```

先戴好并唤醒左手套。本机终端三启动手套输入，预热约 10 秒，确认 `published` 持续递增且没有持续的 `manus_frame_gap`，再启动遥操客户端：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python -m lia_robots.teleop.manus_sharpa \
  --settings lia-workbench/lia_workbench/experiments/expo-ft/manus.sharpa10000.json
```

日志出现 `v4_target_limited` 表示该帧 V4 目标超出硬件活动范围，已按现有限位限制到可达目标；`adjustments` 列出关节、原始目标、采用目标和修正量。该事件不使输入进程退出，客户端仍限制每周期的运动幅度。非法名称、形状及 NaN／Inf 仍拒绝。

手套输入只运行一份，独立遥操和 EXPO 接管共用该服务。接收器已被占用时，新入口在启动 SDK 前报告持有者 PID；复用已有输入服务即可。多个 SDK 争用接收器可能使后来启动的实例报 `No compatible license found` 或设备初始化失败。

本机终端四启动独立臂手遥操：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python -m lia_workbench.experiments.expo_gello \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa-teleop.json \
  --gello-settings lia-workbench/lia_workbench/experiments/expo-ft/gello.sharpa10000.json \
  --seconds 0
```

松开全部踏板并按 Enter 准备，初始保持当前臂手姿态。启动日志应显示 `GELLO 控制后端：streaming_impedance`。客户端等待新鲜手套首帧后才打开机器人连接；首次等待有界，运行中失联不自动恢复。踩 A 后臂手同时进入遥操；机械臂从当前位置建立相对锚点，手部按限位和逐周期速度限制追随手套。再次踩 A 同时保持臂手，松脚不改变已选模式。确认保持后，活动控制循环按 30 Hz 续发同一个手部保持目标，避免等待踏板时触发手部 0.5 秒指令看门狗；不重复提交机械臂目标。停止、故障或控制循环退出后不再续发，手部看门狗继续生效；100 ms 反馈检查不变。B 停止并退出，C 在独立遥操中不启用模型。`--seconds 0` 持续运行到 B、Ctrl+C 或故障；也可改为正数秒数。退出请求确认停止并释放设备。

此入口只订阅关节和输入，不要求相机在线，不自动回 Home。需要小范围启动限位恢复时可显式增加 `--recover-hand`；仍须由实测反馈确认恢复，无法确认就退出。先停止遥操客户端，再退出手套输入；不要同时启动另一套臂手遥操或部署客户端。

### cup_franka_10000 的 29 维／30 Hz RL

此入口在本机 RTX 5090 上运行推理 actor，29 的 GPU 3～6 运行学习器。本机负责 VLA、动作编辑器、critic 候选评分、Franka＋Sharpa 控制、人工接管及回合评分。两端使用同一 `cup_franka_10000` checkpoint；新建 run，不恢复旧 7 维或旧 K 调度的 critic、优化器、replay。默认连续采集 10 个保留并评分的回合，再集中进行固定 20 次 learner 更新。VLA 使用按采集时间合并选择的最新 20 条成功示教，以及在线自主成功窗口，每次 VLA 更新仍采样专家 16＋在线自主成功 48。专家池变更需重启 learner 并使用新的 `EXPO_RUN_NAME`；运行中的池不会热更新，旧 50 条池的 run 不能直接恢复。成功不足时只更新 critic／编辑器；发生过任何人工接管的回合均不进入 VLA 自主监督。混合回合的模型段、人工段与真实成功奖励仍保留并用于 critic／编辑器。

奖励配置为 `data/rewards/single_franka_two_lid_sharpa.jev.json`。当前自动视觉判定未通过验收，每轮停止后必须人工确认终局；阶段分暂不写入训练。完整语义归属 [双杯盖奖励说明](../../lia-policies/lia_policies/pi05_single_franka/README.md#双杯盖与-sharpa-奖励)。

按顺序在独立终端启动；已运行的工位或驱动直接复用。切换到 RL 前，在原终端退出独立 GELLO／纯 VLA 部署客户端。所有本机 ROS 入口均使用根 `expo-ft` Pixi 环境的 domain 43。`local_rtc=true` 表示机器人端调度时序，不要求推理在机器人电脑执行。

本机终端一，机械臂及两路相机，不启动 O30i 手：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft expo-hardware start_hands:=false active_arms:=left
```

本机终端二，左 Sharpa，关闭触觉并保留命令失联停止：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft ros2 run sharpa_driver sharpa_driver --ros-args \
  -p hand_side:=left -p serial:=C5549534C555 \
  -p publish_tactile:=false -p stop_on_command_timeout_s:=0.5
```

本机终端三，只启动左手套输入，不启动另一套机器人驱动：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
pixi run --locked -e expo-ft python -m lia_robots.teleop.manus_sharpa \
  --settings lia-workbench/lia_workbench/experiments/expo-ft/manus.sharpa10000.json
```

手套入口复用 `manus.sharpa10000.json` 中既有数采工作区的 V4 优化器和保存的 Manus 标定，要求该工作区已构建，且其 `retarget-v4` Pixi 环境存在。不要同时启动旧 `cup.sh teleop` 或完整 Manus 遥操 launch。等待出现递增的 `published` 计数。输出固定为 `/teleop/sharpa/left/target`，带 SDK 帧接收时间、22 个具名左手 rad 目标；不会直接发布 `/sharpa/left/command`。接管客户端检查 100 ms 时效、关节名、限位和逐周期速度。

GELLO 设置为 `gello.sharpa10000.json`，串口稳定编号 `FTB8HJZ1`。A 接管／保持，B 结束，C 恢复策略，键码 30／48／46。踩一次 A 后松脚仍是遥操，再踩 A 进入保持；松开 A 后再踩 C 恢复策略。需要重新核对踏板时，在启动机器人客户端前运行下列只读检查，依次踩放三个踏板，并等命令退出以释放设备：

```bash
cd /home/litchi/expo-ft/li-agent-mono
pixi run --locked -e expo-ft python -m lia_robots.teleop.gello \
  --settings lia-workbench/lia_workbench/experiments/expo-ft/gello.sharpa10000.json \
  --seconds 30
```

GELLO 和踏板由接管客户端直接读取，不另启动臂遥操服务。踏板及手套缺失时无法开始接管训练；串口可读不代表现场各轴方向已经验收。

29 终端（先确认选定 GPU 健康、没有旧进程残留显存；四卡学习器）：

```bash
ssh 29
cd /mnt/data/users/zhaohuan/workspace/code/expo-ft
nvidia-smi -i 3,4,5,6 --query-gpu=index,memory.used,memory.total,utilization.gpu,gpu_recovery_action --format=csv
export CUDA_VISIBLE_DEVICES=3,4,5,6
export EXPO_RUN_NAME="sharpa29_batch10_$(date +%Y%m%d_%H%M%S)"
bash scripts/single_franka/run_sharpa_learner.sh \
  --collection_episodes_per_batch=10 --updates_per_batch=20 \
  --transitions_per_update=0 --max_steps=60000 \
  --checkpoint_interval=0 --checkpoint_episode_interval=20
```

本机隧道终端，将 18102 映射到 29 学习器的 8102，供本地 actor 上传回合和接收策略权重：

```bash
ssh -N -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18102:127.0.0.1:8102 29
```

本机另一个终端启动推理 actor，使用本地 checkpoint 和 RTX 5090：

```bash
cd /home/litchi/expo-ft/expo-ft
export EXPO_LOCAL_GPU=0
export EXPO_LOCAL_CHECKPOINT=/home/litchi/expo-ft/cup_franka_10000
bash scripts/single_franka/run_sharpa_actor.sh \
  --learner_uri=ws://127.0.0.1:18102 \
  --deployment_port=8102
```

等待本机 actor 输出 `LOCAL_ACTOR_POLICY_READY`，以及 `EnvClient listening for rollout client on 127.0.0.1:8102`，再启动本机机器人客户端。Jev 直接使用外部 API，无需另启动本地评分服务；客户端从根目录 `.env` 读取 `OPENROUTER_API_KEY`，保留可访问 Jev 的代理环境：

```bash
cd /home/litchi/expo-ft/li-agent-mono
export LIA_HOME="$PWD/.lia"
export NO_PROXY=127.0.0.1,localhost
pixi run --locked -e expo-ft python \
  lia-workbench/lia_workbench/experiments/expo-ft/expo_client.py \
  --config lia-workbench/lia_workbench/experiments/expo-ft/config.sharpa10000.rl.json \
  --uri ws://127.0.0.1:8102 --mode train --reward jev \
  --reward-settings data/rewards/single_franka_two_lid_sharpa.jev.json \
  --gello-settings lia-workbench/lia_workbench/experiments/expo-ft/gello.sharpa10000.json
```

`config.sharpa10000.rl.json` 配合本机 actor 的 8102 端口。实时观测、动作块及 RTC 接续在本机交换，18102 隧道承载训练侧通信。模型生成时继承上一段已承诺动作，前缀长度按预计接续时间计算，并限制在训练支持的 10 步内。客户端实际采用时核对来源时间、轨迹身份和前缀覆盖。每批训练完成后，本机 actor 接收完整策略、校验并预热，再进入下一批采集。learner 的 `Collection progress` 显示本批有效回合数和距离训练所需轮数；`No learner update this episode` 表示本轮只做数据保存，`Collection batch complete` 表示已释放本批训练额度。

每轮最多 120 秒（30 Hz、3600 步），人工接管和保持不重置回合计时，执行 8 步后接续。策略内部超时为 122 秒，给终局处理留余量；实际回合上限仍为 120 秒。这 10 轮使用同一版权重，每轮仍需完成评分、上传及落盘；丢弃回合不计入 10 轮，已保留的失败回合同样计数。前 9 轮结束后直接进入下一轮人工准备，第 10 轮停止后等待固定 20 次 learner 更新，再同步新权重开始下一批。每次包含 20 次 critic 更新及 1 次编辑器更新；VLA 仅在在线自主成功窗口合格时更新。此模式不按 K=40 累积额外额度，也不自动训练不足 10 轮的尾批；恢复原 run 时继续已保存的计数与预算。更换批次大小或更新预算需新建 run。模型 checkpoint 按累计有效回合计数，在第 20、40、60…轮的训练完成后保存；第 10 轮训练后不保存模型。`checkpoint_interval=0` 关闭原来按数据步数触发的保存，`checkpoint_episode_interval=20` 设置独立回合周期。replay 数据和回合日志仍每轮落盘，正常达到训练总步数结束时保留最终 checkpoint；learner 终端按 Enter 仍可手动请求保存。replay 默认 100000 步，可容纳一批 10×3600 步。更改回合时长需使用新的 `EXPO_RUN_NAME`，并依次重启 learner、本地 actor 和机器人客户端加载相同契约。

机器人停止时可按 `h` 回既定 Home；训练内 Home 保持当前手姿，要求完整工位反馈有效。手部未就绪时，使用前面的独立 `deploy_sharpa.py home` 只回机械臂。若明确需要小范围启动限位恢复，可在客户端增加 `--recover-hand`，恢复仍须由实测反馈确认。

每轮在客户端按提示复位场景，再按 Enter 开始；人工接管回合先选 `1` 保留并评分或 `2` 丢弃。终局复核输入 `1` 成功、`2` 失败、`3` 杯子倾倒，其他输入丢弃。成功标准为先将大银盖放到右侧透明杯，再用小帽封住大盖顶部开口。

回合发生执行或输入异常时先停止机器人，整回合排除出 replay，也不计入 10 轮采集预算。停止确认后保留客户端、本机 actor 和学习器连接，返回人工准备提示，按 Enter 才开始新回合。停止未确认时保持暂停，处理设备后按 Enter 仅重新检查停止；通过后才返回准备流程。Home 或 reset 准备失败同样等待人工重试，`q + Enter` 或 Ctrl+C 主动退出。客户端、actor 和学习器须一起更新后重启；断线时仍禁止重发执行结果未知的运动命令。

轨迹接收确认按实际提交时间计算单个控制周期的预算，同时独立检查原轨迹的接续截止时间；超过任一截止时间仍中止回合。`trajectory_acceptance_timing` 记录准备耗时、确认耗时及两项预算，`expo_episode_aborted` 记录退出原因、停止确认和数据排除结果。

先退出机器人客户端并确认停止，再退出本机 actor、29 学习器和隧道，最后停止手套输入与工位驱动。采集与推理并行，集中训练期间暂停采集。首次连接、权重更新及现场吞吐以本次运行日志为准。
