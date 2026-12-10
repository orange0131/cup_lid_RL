# 左 Franka＋Sharpa 模型服务

此入口只启动 OpenPI WebSocket 模型服务，不创建机器人、控制部署客户端或 EXPO learner。

```bash
cd /home/litchi/expo-ft/expo-ft
EXPO_LOCAL_CHECKPOINT="/home/litchi/下载/cap_franka_15000" \
  bash scripts/single_franka/run_sharpa_model.sh --host=127.0.0.1 --port=8000
```

等待 `SHARPA_MODEL_READY` 和实际 WebSocket 监听日志后，模型地址为 `ws://127.0.0.1:8000`。服务提供 `/healthz`；默认本机 GPU 0 和已有 `/home/litchi/ZH/openpi/.venv/bin/python`，可分别用 `EXPO_LOCAL_GPU`、`EXPO_LOCAL_PYTHON` 覆盖。Ctrl-C 关闭模型服务，不执行机械臂或手部回位。

目录 `cap_franka_15000` 对应实际导出标记 `checkpoint 14999`。输入契约为 58 维原始 measured state，依次为左臂位置 7、左臂速度 7、左手位置 22、左手速度 22；按 checkpoint 声明提取位置索引 `0:7` 和 `14:36`，形成 29 维模型状态。单位为 rad。两路 RGB 使用 `observation/image`（cam0）与 `observation/wrist_image`（cam1）。模型输出为 `50×29` 的绝对关节目标，前 7 维是左臂、后 22 维是左 Sharpa。训练时间尺度为 30 Hz；不能直接沿用旧的 7 维、20 Hz 单臂客户端。

模型内部为 32 维 padding，H=50、RTC 最大训练延迟 10。默认使用零 prefix 做纯策略采样；`--rtc-prefix` 启用 checkpoint 训练过的干净动作前缀条件化。仅前 7 维机械臂动作做 delta／absolute 转换，手部动作保持绝对目标；使用 checkpoint 自带的 29 维 norm stats。启动握手包含关节顺序、state 索引、动作语义、频率和 checkpoint／norm 摘要。

启用模型生成时的前缀约束，使用配套的 Li-agent Sharpa 客户端：

```bash
cd /home/litchi/expo-ft/expo-ft
EXPO_LOCAL_CHECKPOINT=/home/litchi/expo-ft/cup_franka_10000 \
  bash scripts/single_franka/run_sharpa_model.sh \
  --host=127.0.0.1 --port=8000 --rtc-prefix
```

服务预热 0～10 步的采样分支后才监听端口。握手声明 `rtc_prefix_protocol=1`、`rtc_prefix_max_steps=10` 和实测推理预算。请求须包含 `rtc_prefix_context`：协议版本、是否存在旧轨迹、观测来源时间，以及存在旧轨迹时的 `50×29` 绝对参考、前缀长度和已接受推理 ID。参考先经过与当前观测配套的 arm delta、归一化和 padding，再交给固定训练 runtime 的 `sample_actions(prefix_actions=..., prefix_length=...)`；模型在每次去噪更新中保留前缀，后续自由动作按训练的条件化方式生成。这是该 checkpoint 的训练期 RTC 路径，不是额外的 VJP soft-mask guidance。

首块、只读推理和独立手姿准备没有已承诺轨迹，显式使用零前缀。连续执行的前缀由客户端按来源时间从已接受命令轨迹采样，覆盖预计推理、等待采用和交接重叠时间，长度限制为训练过的 1～10 步。响应回传来源时间、旧推理 ID、长度及前缀还原误差；客户端核对身份、绝对坐标和时间覆盖。超出训练范围或采用时已过期的前缀拒收，不截短冒充有效。服务不保存跨连接的执行历史，也不启动硬件。

默认任务文本读取训练数据事实中的唯一 prompt；不使用旧杯盖任务文本，也不采用 baseline 中与实际训练数据不同的示例文本。本次为：

> Use the left gripper to pick up the two lids one at a time and place each lid on its corresponding cup, starting with the larger lid, followed by the smaller lid.

只检查元信息、norm 和固定模型 runtime 的版本对应关系：

```bash
bash scripts/single_franka/run_sharpa_model.sh --check-only
```

加载权重并执行合成形状检查，完成后退出，不启动 WebSocket：

```bash
bash scripts/single_franka/run_sharpa_model.sh --smoke-only \
  --report=.deploy/sharpa-model/gpu_validation.json
```

合成输入使用 norm state mean 和均匀 RGB，仅检查权重可恢复、输出形状和数值有限，不用于评价任务效果。现场执行还需适配相同的 Sharpa 29 维／30 Hz 控制契约。
