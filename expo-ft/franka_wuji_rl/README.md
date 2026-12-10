# Franka-Wuji 在线 RL

GPU 端运行 `train.py`，通过 Lia RemoteEmbodiment 控制本地已有的 `robotd`。前台逐步执行 action chunk，后台复用 EXPO-FT 更新 Pi05、edit actor、Q 和 temperature。所有接入代码、依赖与记录留在本目录；原有 EXPO-FT 文件不改。

## 文件与接口

| 文件 | 职责 |
| --- | --- |
| `client.py` | `connect → start → step → stop/close`，关节重排、限幅、观测检查、执行与奖励对齐 |
| `rewards.py` | `judge(RewardContext) → Verdict`；人工输入与 LLM 共用接口 |
| `train.py` / `training.py` | 启动参数、回合管理、异步 learner、chunk 边界发布权重、异常退出 |
| `model.py` / `runtime.py` | Pi05 SFT 加载、动作转换、原 EXPO-FT learner 适配、checkpoint |
| `replay.py` / `recording.py` | 完整回合回放、n-step 采样、NPZ 轨迹与 JSONL 日志 |

client 运行在 GPU 端。机器人端继续使用既有 Lia 服务，无需再部署一份本目录的 client。`robotd.step()` 自带节拍等待；GPU 不额外 sleep。网络、推理、LLM 判断会增加实际动作间隔，这一版不是固定频率的实时控制器。

## 安装

从 **EXPO-FT 仓库根目录**运行以下命令。Python 3.12；GPU 模式至少两张卡，GPU0 推理，其余卡学习。

```bash
git clone https://github.com/pd-perry/openpi.git franka_wuji_rl/vendor/openpi
git -C franka_wuji_rl/vendor/openpi checkout 46407a41183b037313a383ff679683f2773b766d
# 准备固定版本的 Lia 包；GPU 机器也需要能读取这个 li-agent 提交。
export LIA_AGENT_REPO=/home/user/workspace/litchi/li-agent
mkdir -p franka_wuji_rl/vendor/lia-robots
set -o pipefail
git -C "$LIA_AGENT_REPO" archive 508a519ecb54fe27fb6f48845cbf4c0bba62edae lia-robots | \
  tar -x --strip-components=1 -C franka_wuji_rl/vendor/lia-robots
uv sync --project franka_wuji_rl --locked --python 3.12 --extra train --group test
```

`vendor/` 与 `.venv/` 不提交；推到 GPU 服务器后需执行上述安装。新项目从仓库根目录直接导入 `expo_ft` 源码，显式声明运行依赖，不安装旧项目的 `pyproject.toml`，因为旧配置指向另一个 OpenPI 路径。

`lia-robots[remote]` 已是新项目的必装依赖，安装完整分发包及 Hydra/SciPy 等基础依赖，不启用 `pyroki`。环境对齐 Lia：Python 3.12、websockets ≥15 且 <18；锁文件固定具体版本。无需修改 lia-robots 或原 EXPO-FT 的依赖声明。

上述 `git archive` 只把固定提交中的 Lia 包复制到新目录，不修改 li-agent 工作区。`vendor/` 不提交，GPU 部署必须同样准备源码；`LIA_AGENT_REPO` 可指向 GPU 机器上的 li-agent checkout。安装后使用标准导入，无需设置源码 `PYTHONPATH`。

这里只使用在线 NPZ 回放，不调用 RLDS 数据加载器，因此不安装 TensorFlow/dlimp/tensorflow-datasets；OpenPI 已在 RLDS 加载入口按需导入它们。TensorFlow Probability 的 JAX backend 仍作为训练依赖保留。详见 [Lia remote 环境与验证](docs/lia-robots-remote-requirements.md)。

只运行 client 和 CPU/RPC 测试，准备好上面的源码后：

```bash
uv sync --project franka_wuji_rl --locked --python 3.12 --group test
franka_wuji_rl/.venv/bin/python -m pytest -q franka_wuji_rl/tests
```

此命令会安装 `lia-robots[remote]`，但不会安装训练 extra。若已安装训练环境且希望保留它，运行 `uv sync` 时继续带 `--extra train`。

## 检查模型与启动

提供的 `/home/user/Downloads/29999/params/_METADATA` 的全局参数形状符合 **54D Pi05**；未发现独立 LoRA 参数，在线训练沿用当前配置初始化 LoRA。检查读取 Zarr 的全局 shape，不把 Orbax 写入分片大小当成模型宽度。最后一次目录检查发现归一化文件在 `assets/tomato_1002_ab190_full_v1_30hz/norm_stats.json`。仍通过显式参数绑定，启动 manifest 记录其 SHA256。

```bash
franka_wuji_rl/.venv/bin/python -m franka_wuji_rl.train --inspect-checkpoint
```

`model.py` 内置按 Lia pi05_car 契约重建的配置：50步、54维，左臂7/左手20/右臂7/右手20，只有双臂采用相对起始状态的 delta，三路 RGB，224 resize，quantile normalization。**这不是从原始 SFT 配置文件读取的结果**；权重本身不能证明图像预处理、prompt 和频率完全相同。如原训练存在额外转换，使用 `--config-factory your_module:make_config` 提供原始 `openpi.training.config.TrainConfig`；该模块也放在本目录。显式 checkpoint 与 norm 参数会覆盖返回配置中的路径。

下面的环境变量须填写实际 SFT 任务指令和动作频率；频率还必须与 robotd 声明一致，不应使用本体默认的 2 Hz 来猜模型频率。

```bash
export FRANKA_TASK='填写训练时的任务指令'
export FRANKA_HZ='填写训练时的控制频率'

# CPU 参数、元数据与 norm 检查，不连接机器人。
franka_wuji_rl/.venv/bin/python -m franka_wuji_rl.train \
  --checkpoint /home/user/Downloads/29999 \
  --norm-stats /home/user/Downloads/29999/assets/tomato_1002_ab190_full_v1_30hz/norm_stats.json \
  --instruction "$FRANKA_TASK" --control-hz "$FRANKA_HZ" --preflight
```

将 `--preflight` 换成 `--check-model`，会在两张 GPU 上加载权重，完成基础策略推理、一次合成 batch 更新、Q 筛选推理；不连接机器人、不保存更新后的权重。这用于检查 checkpoint 与训练代码的兼容性，不能验证真实任务效果。

完成上述安装、本地 robotd 已启动后：

```bash
CUDA_VISIBLE_DEVICES=0,1 franka_wuji_rl/.venv/bin/python -m franka_wuji_rl.train \
  --checkpoint /home/user/Downloads/29999 \
  --norm-stats /home/user/Downloads/29999/assets/tomato_1002_ab190_full_v1_30hz/norm_stats.json \
  --endpoint ws://ROBOT_HOST:PORT --robot-id franka_wuji \
  --instruction "$FRANKA_TASK" --control-hz "$FRANKA_HZ" \
  --reward human --replan-steps 8 --episode-steps 200 \
  --output franka_wuji_rl/runs/first
```

`endpoint` 与 `robot-id` 必须对应你的 robotd 配置。认证 token 可通过 `LIA_ROBOT_TOKEN` 提供，不写进 manifest。默认相机 `cam0/cam1/cam2` 对应外部/左腕/右腕；状态字段 `joint_pos`，均可通过参数修改。

## 人工与 LLM 奖励

默认 rollout 中，每个已执行动作返回观测后，非阻塞检查终端：

- `1` + Enter：成功，终止回合，末步 reward=1。
- `2` + Enter：失败，终止回合，reward=0。
- `q` + Enter：中止回合，标记 truncated。
- 无输入：继续执行，reward=0。`Ctrl-C` 结束训练。

回合结束后停止机器人，等待操作者复位场景和姿态、按 Enter 开始下一回合。`remote.reset()` 本身不代表机械臂归位或物体复位。可用 `--prepare-episode module:function` 注入明确的自动复位实现，回调接收回合序号并在停机期间执行。

LLM 只需实现一个函数，无需了解 robotd、回放或 learner：

```python
# franka_wuji_rl/my_reward.py
from franka_wuji_rl.types import RewardContext, Verdict

def judge(context: RewardContext) -> Verdict:
    # 使用 context.after.images、joints、instruction；可比较 context.before。
    # 在这里实现真实模型调用、超时、解析和置信度策略。
    result = task_judge(context)  # 你自己的实现
    return Verdict(reward=result.reward, terminated=result.done,
                   success=result.success, reason=result.reason)
```

启动增加 `--reward llm --llm-judge franka_wuji_rl.my_reward:judge`。当前回调同步执行，会占用控制周期；未附带具体供应商调用或假 LLM 结果。判断异常会停止机器人，已确认执行的最后一步仍记录为 `reward_unavailable`，不送入训练。远程 step 超时的执行结果未知，不自动重放，也不伪造后继观测。

## 训练与数据语义

- 首次 learner 更新前，只执行 SFT 基础动作，避免随机 Q 筛选。默认至少32个有效窗口、且有成功回合才更新；成功样本供 Pi05 BC，所有有效回合供 Q/edit actor。尚无成功回合时不会更新。`--actor-all-episodes` 可改为全回合 BC。
- 默认采样50步，执行前8步后重规划。模型权重只在新 chunk 开始时切换。终止时丢弃未执行动作；轨迹中只把实际下发动作作为学习目标。
- 记录提议动作、限幅后的下发目标、前后实测状态/图像、来源时间戳、RPC 起止时间、奖励、终止原因、policy version 与 chunk 索引。下发目标与实测关节状态分开保存，不能把 RPC 返回当作到达目标。
- 完整回合进入 replay。每个 n-step 窗口的未来动作全部相对于同一起点观测做 delta/normalize；不会混入每一步自己的相对坐标。保留最终观测，不跨回合采样。少于8步的末尾窗口不用作 Q 样本；包含 truncated 边界的窗口排除。BC 的50步尾部不足时重复最后一个实际目标。
- Pi05 若在 prompt 中编码离散状态，Q bootstrap 使用后继观测的 token，避免误用起点状态。
- 每个采集步默认给 learner 一个更新额度，每次含 `--utd-ratio` 次 critic 更新；在回合结束后发放。退出完成正在进行的更新并保存；若短程运行还没更新且数据已满足条件，会先更新一次。不会无限等待清空全部剩余额度。
- `--capacity` 按步限制回放，并整回合淘汰。默认1000步；三路原始图像保留在内存，640×480 RGB 时仅图像约2.8 GB，应按内存调整。磁盘档案不随 replay 淘汰。
- 可通过 `--demo-dir` 加载本目录写出的 NPZ 回合。**尚不直接支持 LeRobot/RLDS 格式的示教导入，也未实现整次 RL 断点续训**。已有 SFT checkpoint 是启动基础；RL checkpoint 保存完整 learner/optimizer/target 状态以供后续扩展恢复。

输出为 `manifest.json`、`episodes/*.npz`、`rollouts.jsonl`、`updates.jsonl`、`checkpoints/`。新运行必须用新输出目录，不覆盖旧数据。回合在边界落盘；正常异常退出尽量保存已完成步骤，进程被强杀时当前内存回合可能丢失。

## 验证范围

Python 3.12 下的 CPU 测试覆盖 fake embodiment/learner：54D 重排和限幅、动作/观测/奖励对齐、停止与错误、完整回合回放、delta 起点、NPZ 往返、异步发布与保存。另有独立进程中的 Lia EmbodimentServer 与真实 RemoteEmbodiment RPC 测试，验证54D、三相机、来源时间、动作重排及关闭会话后重连。提供权重的 CPU metadata/norm preflight 已通过。GPU `--check-model` 与真实 robotd rollout 尚未执行；部署时这两项仍是验收步骤。
