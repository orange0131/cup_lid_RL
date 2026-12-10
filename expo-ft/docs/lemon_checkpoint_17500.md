# 双 UR SFT checkpoint：17500

用户于 2026-10-21 提供 `/home/descfly/ws/expo-ft/17500`，报告成功率约 80%。这是用户提供的实测信息；本次没有复测成功率、试验次数或评估条件。

后续 EXPO-FT 适配优先使用此已训练策略作为初始化候选；pi05_base 保留为其基础模型背景，不再默认从 base 重新开始任务训练。范围仍是双 UR 12 维机械臂动作、replan_steps=8。

## 本地检查结果

- 存在 OpenPI/Orbax OCDBT 参数树：`17500/params`，顶层为 params，包含 nnx 的 value 包装；与仓库 FlexibleCheckpointWeightLoader 支持的格式一致。
- 归一化文件：`17500/assets/ur_o30/lemon_wrist_nextstate_no_stationary/norm_stats.json`。
- state/actions 的 mean、std、q01、q99 均为 12 维有限数；std 非负，q01 <= q99。
- 参数树元信息未发现 LoRA 叶子。这只说明当前保存的树没有显式 LoRA 参数，不能单凭此区分全参数训练或已合并 LoRA。
- 校验清单中 24 个文件均存在且大小匹配。未重新计算约十余 GB 参数内容的哈希，也未做完整权重反序列化或推理验证。
- 目录没有 train_state。根元信息虽提及该项，但现有目录应按策略参数导出处理，不作为带优化器状态的原训练恢复点。
- 尝试通过已有临时 CPU 环境读取 Orbax 全局数组元信息未及时返回，已中断；不据分片 write_shape 推断全局参数形状。

## 后续加载参数

以下是仓库现有加载器对应的路径值，需与双 UR 模型和数据适配一起配置，不能直接配默认 DROID 配置运行：

```text
pi05_weight_loader_path = /home/descfly/ws/expo-ft/17500/params
pi05_assets_dir = /home/descfly/ws/expo-ft/17500/assets
pi05_asset_id = ur_o30/lemon_wrist_nextstate_no_stationary
```

`/home/descfly/ws/online RL/openpi/src/openpi/training/config.py` 中发现匹配资产名的历史配置 `pi05_lemon_arm12_nextstate_filtered`，继承 `pi05_lemon_arm12_full`：pi05=True、action_dim=32、action_horizon=50、max_token_len=256、离散状态输入；其适配器选择 12 维机械臂状态、三路图像，输出绝对关节目标 rad。以上是匹配的历史代码线索，checkpoint 本身没有保存足够配置证明这些就是当时部署设置，需沿用成功部署脚本进一步核对。

## 2026-10-21 部署 bundle 核对与接入进度

用户新提供的 `pi05_lemon_17500_train_deploy_bundle_20261021` 现为权威依据。其训练配置确认 full FT、内部 action_dim=32/action_horizon=50、max_token_len=256、离散状态输入；17500 单 prompt 部署确认 12 维绝对关节角、三路 RGB、10 Hz、keep_hands_current。以上取代此前仅由历史配置推测的部分。

当前已补齐 OpenPI expo_ft 依赖、双 UR 模型变换、连续 demo 读取、ROS bridge 与训练入口；模型配置见 `dual_ur/model.py`，执行与验证步骤见 `lemon_expo_quickstart.md`。CPU/mock 检查通过；实际 GPU 参数加载、梯度更新与真机联调仍未执行。

沿用 checkpoint 自带 norm_stats；不要替换为官方 base 或另一数据版本的统计。在线 RL replay 使用实际执行的 12 维命令、连续真实观测及匹配 reward；不能把 nextstate/去静止帧处理后的监督标签直接当成已执行动作或连续 RL transition。既有 SFT 参数仍可作为初始化候选。

下一步应先复现该 checkpoint 的离线推理与原部署输入输出，再补齐双 UR EXPO 配置和服务器更新验证。原 checkpoint 保持不变，新的 RL 输出另存。
