# 双 UR + 17500：EXPO-FT 启动说明

> 当前双端启动请使用 [双 UR EXPO 启动手册（2026-10-28）](lemon_dual_ur_startup.md)。下文保留 2026-10-21 的适配记录，其中环境状态、服务器命令和未验证事项以新手册及 [离线验证报告](lemon_offline_validation.md) 为准。

2026-10-26 已通过 17500 GPU 加载、两次完整 EXPO 更新及更新后推理；真机闭环与 checkpoint 保存恢复仍待验证。

## 接口及运行方式

- 初始策略：`17500/params`，对应完整参数 SFT；不是从 pi05_base 重新开始。
- 使用其随附 `assets/ur_o30/lemon_wrist_nextstate_no_stationary/norm_stats.json`，不重新估计统计。
- 模型：pi05=True，32 维内部动作，预测 50 步，max_token_len=256，离散状态输入。
- 环境：左臂 6 维 + 右臂 6 维绝对关节角 rad；读取 52 维状态时选 `[0:6,26:32]`。
- 左右关节顺序均为 shoulder_pan、shoulder_lift、elbow、wrist_1、wrist_2、wrist_3。
- 主相机 cam0、左腕 cam1、右腕 cam2，RGB；模型输入按比例缩放并补边至 224×224。
- 10 Hz，replan_steps=8；限幅后实际发送的命令回传并写入 replay。
- 单次目标相对当前关节角最多变化 4°，轨迹时长 0.15 秒；限制直接复用 bundle 实现。
- 双手不进入策略动作；启动前用原有系统完成抓铲和手部姿态准备，运行期间保持姿态。
- 每轮需要操作员复位并清空杯子。客户端终端出现提示后，完成准备再按 Enter；没有自动清杯或自动回零。

当前沿用仓库的远程推理架构：**GPU0 负责 EXPO 动作采样，其余 GPU 异步更新；机器人电脑负责 ROS、逐步执行和 reward**。客户端 5090 在此架构下不运行 π0.5。网络每控制步上传三路 224×224 图像并回传动作，不是把整个 checkpoint 每步传给客户端。

原部署是每次执行 20 步并做时间延迟补偿；本入口是普通 EXPO、每次 8 步、delay=0，没有移植原部署的跳帧补偿。10 Hz 是目标节拍，公网 RTT 和推理耗时可能使它达不到。先测实际延迟与 8 步基线成功率；若需要离线本地推理或 Real-Time EXPO，另行接入，不能直接放宽观测超时掩盖延迟。

## 1. 服务器依赖与模型验证（无机器人）

把仓库、`17500`、OpenPI 依赖及选定数据放到服务器。服务器目录可以不同，以下命令均在仓库根运行。机器人配置里的绝对路径仅在客户端使用。

```bash
bash scripts/lemon/setup_server.sh
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src"
python -m scripts.lemon.preflight --checkpoint "$PWD/17500" --require-training-deps
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python -m scripts.lemon.smoke_model --checkpoint "$PWD/17500"
```

模型 smoke 必须输出 `shape: [50, 12]`、`finite: true`。这只验证单策略加载和推理，不代表 EXPO 更新通过。模型 tokenizer 等缓存可能仍需首次下载。

依赖使用 pd-perry/openpi 的 expo_ft 分支提交 `46407a41183b037313a383ff679683f2773b766d`，不修改 bundle 的训练代码。本机已补齐该依赖；脚本对已有不同版本会报错，避免覆盖其改动。尚未验证 RTX PRO 5000 上的 JAX/CUDA 运行情况，若 smoke 在 CUDA/JAX 初始化失败，先根据实际报错解决环境。

## 2. 准备少量已核实的连续 demo

优先检查以下原始连续数据，而非 nextstate/no_stationary SFT 派生数据：

```text
/home/descfly/company-remote-2/real/scoop-lemon/datasets-pi05/wrist_reset_20261008/lemon_move_wrist_reset_20261008
```

已核查元信息：224 个 episode、77243 帧、10 Hz；episode 0 抽样读取为 279 帧，state52/action12，时间连续，action 不等于 next-state。相关转换说明明确 action 来自 UR joint_trajectory 命令。未逐条验证 224 条的结果；episode 可能是 rosbag 按缺口拆出的片段，不能把转换成功当作任务成功。

复制 `configs/robot/demo_manifest.example.json` 为自己的 manifest。逐条查看所选 episode 的主相机视频，选择包含完整结果的片段，填写：

```json
{
  "schema_version": 1,
  "action_semantics": "absolute_joint_target_rad",
  "action_source": "executed_joint_command",
  "continuous_frames": true,
  "episodes": [{"episode_index": 0, "success": true}]
}
```

上面的 episode 0/success=true **只是格式示例，不是对该片段的结论**。建议先选 2 条人工核实的完整成功片段；也支持失败片段标 false。奖励加到最后一个有下一帧观测的 transition，终止 mask=0；不凭空补最后一帧之后的动作结果。数据输入依次检查字段名、维度、连续时间、视频 FPS/长度及解码。

```bash
export EXPO_DATASET=/实际服务器路径/lemon_move_wrist_reset_20261008
export EXPO_DEMO_MANIFEST=/实际路径/audited_demos.json
python -m scripts.lemon.preflight --dataset "$EXPO_DATASET" \
  --manifest "$EXPO_DEMO_MANIFEST" --num-demos 2
```

manifest 示例文件默认未核实且为空，会拒绝启动。原始数据和 checkpoint 不改写。

## 3. 机器人电脑的 ROS 与 reward

继续使用原先能部署 17500 的 ROS 2 Jazzy 环境、双 UR 驱动和三路相机节点。`ur_overlay/setup_env.sh` 依赖该目录下已有 `.venv`；bundle 只包含代码时，不要假定该虚拟环境也被打包。可以在原 ROS 环境中补齐轻量客户端依赖：

```bash
# 在原有 ROS Jazzy/Python 3.12 环境中执行；沿用 cv2 和 cv_bridge。
python -m pip install -r scripts/lemon/requirements-client.txt
export ROS_DOMAIN_ID=44
export RMW_FASTRTPS_USE_SHM=0
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src"
python -m scripts.lemon.smoke_env
```

`smoke_env` 只生成假画面和假关节，不接硬件，预期总 reward=1。真机 bridge 为 `configs/robot/lemon_17500_bridge.json`；它指向本机 bundle 的 `ur_overlay` 和 `configs/robot/lemon_17500_deploy.yaml`。更换客户端目录时改这两个绝对路径及 YAML 的 robot_config/action_library。

主相机 reward 使用原图 1280×800 RGB，映射 cam0→main，配置为 `configs/reward/lemon_fixed_1280x800/config_rgb.json`。先确认当前相机裁剪、杯位与参考图一致；主相机与三路来源时间戳必须有效。评分在每次新观测时运行，空杯稳定后才 armed，入杯稳定后只奖励一次；成功/超时后先 hold，再人工 reset。

新 bridge 会读取原 UR 接口状态，不会启动驱动、连接手驱动、自动上电或抓铲。通信断开、超龄状态、非法动作会停止继续派发；最后一次命令超过 1 秒没有新命令时，本地 watchdog 请求保持当前位置并锁定到下次 reset。这不是硬件急停的替代品。

## 4. 连接和启动在线流程

默认服务只监听 localhost。公网 GPU 可通过现有 SSH 连接建立转发，避免直接暴露可发送机器人指令的未认证 WebSocket。机器人电脑保持转发终端运行：

```bash
ssh -N -L 8102:127.0.0.1:8102 用户@服务器
```

服务器另一个终端，在模型 smoke 和 demo 检查通过后运行：

```bash
source .venv/bin/activate
export EXPO_DATASET=/实际服务器路径/lemon_move_wrist_reset_20261008
export EXPO_DEMO_MANIFEST=/实际路径/audited_demos.json
# 可改 EXPO_SFT_CHECKPOINT；默认仓库根的 17500。
bash scripts/lemon/run_server_async.sh
```

默认从 8 张卡中先使用 5 张：GPU0 采样，GPU1–4 做 4 卡 FSDP 更新，batch_size=8、UTD=1，其余 3 张暂留空。OpenPI 只沿可整除的维度分片，直接设 7 卡 FSDP 会让许多参数退回复制，因此首轮选择 4 卡分片。只有 4 张卡时可先用 `CUDA_VISIBLE_DEVICES=0,1,2 EXPO_BATCH_SIZE=4 EXPO_FSDP_DEVICES=2`（1 推理＋2 更新）。以上未完成显存实测；全参数初始化/更新与默认 DROID LoRA 的需求不同。待首轮稳定后再调整设备布局与 batch。

客户端在 ROS 环境中运行：

```bash
export EXPO_UR_DRIVER_CONFIG="$PWD/configs/robot/lemon_17500_bridge.json"
export EXPO_SERVER_HOST=127.0.0.1
bash scripts/lemon/run_client.sh
```

服务器先用离线观测完成 EXPO 推理 warmup，再接受客户端并创建环境。客户端打印人工 reset 提示后，操作员完成准备再按 Enter。训练更新在第一轮结束且 replay 足够后启动。更新线程报错会向主循环传播；断线不会自动重发交付状态未知的动作。

默认本地离线 W&B 日志；输出在 `checkpoints/lemon/<run_name>`，不会覆盖 17500。改运行名用 `EXPO_RUN_NAME`。replay_capacity 默认 10000，限制主机内存占用，与 max_steps 独立。

## 验证范围与下一步

安装目录 27 项 CPU 测试通过，检查覆盖观测/关节映射、命令限幅回传、过期状态拒绝、一次性 reward、终止时不再派发动作、RPC 断线不重发、连续 demo 读取。合成 smoke 已通过；bundle 导入和配置解析通过且未实例化机器人。

仍需依次完成：服务器 17500 推理 smoke → 选定 demo 标注 → EXPO 首次梯度更新与保存/恢复验证 → 机器人现有 ROS 接口联调 → 8 步 SFT/EXPO 成功率和时延测量。用户报告的原 80% 成功率不能直接作为新配置结果。自动 reward 仍缺独立失败视频评估。
