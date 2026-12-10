# 双 UR EXPO 离线验证

此流程使用 `17500` 初始化，不连接机器人，不创建 RPC 环境，也不改写原始 LeRobot 数据。

## 数据与标签

服务器数据：`/mnt/data/users/shicheng/workspace/data/lemon_move_wrist_reset_20261008`。

用户于 2026-10-26 请求整理此前确认的成功数据。清单将用户提供的数据集成功标注作为标签来源，不宣称独立逐条人工复核成功结果。未拆分、在原始质量报告推荐列表内、至少 51 帧的片段进入清单；拆分片段保留待核验，不标为失败，也不逐段赋予成功奖励。末尾奖励是 episode 结果标签，不是视觉测得的入杯时刻。

在服务器项目目录执行：

```bash
cd /mnt/data/users/shicheng/workspace/code/expo-ft
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/expo_ft/agents/vla/openpi/src:$PWD/expo_ft/agents/vla/openpi/packages/openpi-client/src"
export EXPO_DATASET=/mnt/data/users/shicheng/workspace/data/lemon_move_wrist_reset_20261008
export EXPO_VALIDATION_DIR="$PWD/.deploy/validation-20261026"
python -m scripts.lemon.prepare_demos \
  --dataset "$EXPO_DATASET" --output "$EXPO_VALIDATION_DIR" \
  --user-confirmed-success --validate-all
export EXPO_DEMO_MANIFEST="$EXPO_VALIDATION_DIR/success_manifest.json"
```

输出 `success_manifest.json`、`pending_episodes.json`、`data_validation.json`。全量验证逐个 episode 调用正式加载器，解码三路视频所有帧，并检查动作、时间连续性、视频帧数、单次终止奖励，避免同时保留全部图像。

## 完整更新验证

当前 Blackwell 服务器先按下方“RTX PRO 5000 Blackwell 运行库”一节准备独立运行库。选择未被其他任务占用的 5 张 GPU；第一张用于推理，后四张用于 FSDP 更新。下面编号仅对应本次检查，不保证将来空闲。

```bash
export CUDA_VISIBLE_DEVICES=7,1,2,3,4
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export NCCL_SOCKET_IFNAME=lo  # 单机多卡；避免当前服务器默认选到 ansm0
export OPENPI_DATA_HOME=/mnt/data/users/shicheng/.cache/expo-ft-openpi
export WANDB_MODE=disabled
# 复用本次已编译的 Blackwell 训练图；其他服务器可省略，使用包装脚本默认缓存。
export JAX_COMPILATION_CACHE_DIR=/mnt/data/users/shicheng/.cache/jax-cudnn98
bash scripts/lemon/with_blackwell_runtime.sh python train_pi_robo_async.py \
  --config=configs/model/expo_dual_ur_config.py \
  --config_task=configs/task/lemon_dual_ur.py \
  --dataset_path="$EXPO_DATASET" --num_data=2 \
  --run_name="offline_validation_$(date +%Y%m%d_%H%M%S)" \
  --output_dir="$EXPO_VALIDATION_DIR/runs" \
  --batch_size=8 --fsdp_devices=4 --replan_steps=8 --delay=0 \
  --offline_ratio=0 --utd_ratio=1 --replay_capacity=1500 \
  --offline_smoke_steps=2
```

使用正式的模型、replay、BatchProcessor 和 agent.update；验证更新前后推理为有限 `(50,12)` 动作，critic/π0.5 梯度非零，loss 有限，以及 π0.5、critic、图像编码器、编辑器、温度优化器的步数增长和实际参数变化。参数对比使用固定全局坐标，每个参数叶子最多抽取 32 个值，避免 JIT 重新分片后比较到不同位置；这不是逐元素完整权重校验。运行两次以覆盖 π0.5 学习率 warmup。报告为运行目录中的 `update_validation.json`；只有 `status=passed` 才表示通过。此入口不测试机器人、网络实时性或 checkpoint 保存恢复。

默认启动脚本只选两条 demo，容量 10000。若将来使用成功清单中的全部轨迹，应设 `EXPO_NUM_DEMOS=0`，并把 `EXPO_REPLAY_CAPACITY` 增大到至少全部 transition 数量（可用 100000）；原始图像解码和 replay 占用会显著增加。全量清单可用不等于必须一次全部装入。

## 当前服务器的多卡通信

默认 NCCL bootstrap 选到 `ansm0:169.254.224.12` 时，小型四卡归约测试等待不返回；仅设置 `NCCL_SOCKET_IFNAME=lo` 后，同一测试返回 `[6,6,6,6]`。此配置用于本项目单机多卡启动，可以通过同名环境变量覆盖。没有禁用 GPU P2P 或调整系统网络。

`train_pi_robo_async.py` 已在模型加载之前增加更新卡之间的归约检查；启动脚本默认采用 `lo`。参数说明见 [NVIDIA NCCL 文档](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-socket-ifname)。


## RTX PRO 5000 Blackwell 运行库

当前 PyPI `torch==2.7.1` 环境带入 CUDA 12.6/cuDNN 9.5.1。cuDNN 9.5.1 的支持矩阵不包含 Blackwell；服务器已装有 CUDA 12.8，另将 cuDNN 9.8 安装在项目独立目录，避免覆盖系统库或修改共享环境。参考 [cuDNN 9.5.1 支持矩阵](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.5.1/reference/support-matrix.html) 和 [cuDNN 9.8 发布说明](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.8.0/release-notes.html)。

```bash
uv pip install --python .venv/bin/python --target .deploy/blackwell-runtime \
  --no-deps nvidia-cudnn-cu12==9.8.0.87
uv pip install --python .venv/bin/python --target .deploy/blackwell-nccl \
  --no-deps nvidia-nccl-cu12==2.28.9
# 在此前的完整更新命令前加包装入口，其他参数不变：
bash scripts/lemon/with_blackwell_runtime.sh .venv/bin/python train_pi_robo_async.py ...
```

包装入口仅影响被启动的命令及子进程。它预加载 NCCL、cuDNN、cuBLAS、CUDA runtime 和 NVRTC，避免 Torch 的 RPATH 抢先加载旧运行库，并使用独立 JAX 编译缓存。CUDA 库目录可用 `EXPO_CUDA_LIB_DIR` 指定，cuDNN 库目录可用 `EXPO_CUDNN_LIB_DIR` 指定；默认分别为 `/usr/local/cuda-12.8/lib64` 与项目 `.deploy/blackwell-runtime/nvidia/cudnn/lib`。NCCL 默认位于项目 `.deploy/blackwell-nccl/nvidia/nccl/lib`，可以通过 `EXPO_NCCL_LIB_DIR` 指定。此包装入口用于这里验证的 JAX EXPO 路径，不代表已经验证 Torch CUDA 训练。

完整更新曾在执行时报 `CUDA_ERROR_ILLEGAL_ADDRESS`。Compute Sanitizer 已定位到 `ncclDevKernel_SendRecv` 的 `Invalid __shared__ write`，调用路径为 XLA `AllToAll`；不能仅据后续 cuDNN 初始化失败就将根因归为卷积。归约/AllGather 自检通过也不覆盖这条路径，因此启动前自检现同时覆盖 `psum` 和 `all_to_all`。

NCCL 2.28.9 的最小 All-to-All 在每个分片长度 32、8192、1048576 下均通过数值校验。参数验证通过分片的全局索引定位固定坐标，再读取单卡上的小片段；避免全局切片在 JAX 0.5.3 下触发完整参数聚合。

## 2026-10-26 最终验证结果

运行 `offline_validation_20261026_l` 于服务器时间 21:36:08 通过，退出码 0。日志同时包含 `PARAMETER_PROBES_PASSED`、`MODEL_SMOKE_PASSED` 和 `OFFLINE_SMOKE_PASSED`。

- 数据完整加载：212 条用户标注成功的未拆分片段，74876 transitions，三路视频逐帧解码，0 错误；12 个拆分片段待核验。
- 模型初始化：17500；实际更新使用清单前两条 demo、974 transitions。batch=8、FSDP=4、UTD=1、replan_steps=8，π0.5 full FT；有效动作只含双臂 12 关节。
- 设备：物理 GPU 7 推理、1/2/3/4 更新。JAX 0.5.3、实际加载 NCCL 2.28.9、cuDNN 9.8.0，使用 CUDA 12.8 库和 `NCCL_SOCKET_IFNAME=lo`。
- π0.5、critic、图像编码器、编辑器、温度优化器均从 step 0 更新至 2；所有记录的标量指标有限，actor/critic 梯度范数非零，next_q_nan_ratio=0。
- 更新后动作形状 `(50,12)`，所有元素有限。没有连接机器人。
- 本地相关回归测试：34 passed；验证进程已退出，使用的五张 GPU 显存释放。

| 检查 | 第一次更新 | 第二次更新 |
| --- | ---: | ---: |
| actor loss | 0.0190791 | 0.00890315 |
| critic loss | 3.93361 | 0.56511 |
| actor grad norm | 0.346331 | 0.120486 |
| critic grad norm | 31.534 | 11.9931 |
| update 调用耗时（秒） | 20.25 | 16.52 |

上述耗时来自已缓存训练图的一次两步验证，包含更新和推理参数缓存刷新，不是长期吞吐测试或机器人控制周期。第一次编译训练图此前约需 9 分钟，初次状态变化也可能触发额外编译。

固定全局坐标抽样的最大参数绝对变化：

- `pi05`：`8.9406967e-08`
- `critic`：`0.00060038269`
- `encoder`：`0.00060036377`
- `editor`：`0.00060040236`
- `temperature`：`0.00059973693`

本机最终报告：`.deploy/validation-20261026/update_validation.json`；服务器原始报告：`.deploy/validation-20261026/runs/offline_validation_20261026_l/update_validation.json`。配套日志为 `update-l.log`、`update-l.exit`，诊断证据为 `memcheck-i.log`、`alltoall-228.log`。

本次仅确认离线加载、完整更新及更新后推理路径。未验证真机闭环、reward 独立失败集准确率、网络实时性或 checkpoint 保存恢复，也未生成正式训练 checkpoint；两次更新不代表任务成功率提升。
