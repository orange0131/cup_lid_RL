# Cup lid RL

**双臂盖盖子摇茶 Subtask 14999** 请使用[双臂部署说明](docs/deployment.md#dual)。本机 GPU 运行 π0.5，本机工位负责三路 RGB、双臂双手控制、双 GELLO、Manus、踏板和录制。29 服务器的 0–3 号 GPU 运行原仓库 EXPO-FT 的 EXPOLearner，按原配方联合更新 π0.5 VLA、两组 LoRA、critic 和编辑器。在线 RL 和 JEV 只作用于盖杯阶段，摇茶与放杯归位沿用原始 14999。双臂入口在 `dual/` 和 `scripts/dual*.sh`，候选策略由操作员在回合间切换。

## 上游单臂流程

Franka 左臂 + Sharpa 左手的 EXPO-FT 部署、人工接管和分批强化学习。模型推理在机器人电脑，本仓库同时包含远端 learner 的训练代码和实际使用的 OpenPI 源码。

| 目录 | 内容 |
| --- | --- |
| `li-agent-mono/` | ROS 工位、Franka/Sharpa 驱动适配、GELLO/手套/踏板、RTC 客户端、评分与记录 |
| `expo-ft/` | 本地 actor、29 服务器 learner、replay、LoRA/VLA/critic/编辑器、测试和训练入口 |
| `expo-ft/expo_ft/agents/vla/openpi/` | 从 29 导出的实际 OpenPI 源码及许可证，普通文件随 clone 获取 |
| `third_party/gello_input/` | 当前使用的 GELLO 输入代码及其许可证 |
| `scripts/` | 生成本机路径、安装模型环境和按角色启动的入口 |
| `docs/deployment.md` | 新电脑/服务器安装、资源迁移和完整启动顺序 |
| `provenance/` | 原代码版本、服务器源码哈希及差异说明 |

当前约定：29 维物理动作、30 Hz、120 秒回合、50 步预测/8 步执行。每 10 个保留并评分的回合执行 20 次 learner 调用；每 20 个有效回合保存模型 checkpoint。一次调用含 20 次 critic 更新和 1 次编辑器更新。VLA 专家池 20 条，采样专家 16 + 在线自主成功 48；包含人工接管的回合保留给 critic/编辑器，整回合排除出 VLA 自主成功监督。

从以下命令开始，然后按 [部署说明](docs/deployment.md) 配置资源与设备：

```bash
git clone git@github.com:orange0131/cup_lid_RL.git
cd cup_lid_RL
```

仓库保存代码、任务配置、测试、锁文件和模型资源清单。SFT/RL 权重、示教数据、回合记录和缓存另行迁移。Jev 的 API key 放在 `li-agent-mono/.env`；本机路径写入忽略跟踪的 `.local/`。

Manus/Sharpa SDK 及 V4 重定向工作区须由有权限的用户在目标电脑单独准备，不能从本仓库 clone 获取。机器人 Pixi 环境还依赖 `pypi.litchibot.top` / `pypi.litchibot.top/simple` 的既有包源和网络权限。旧代码中的原机器路径保留作参考；根目录启动入口使用生成的 `.local/` 配置。

组件及随附第三方文件保留各自许可证；本仓库未用统一许可证覆盖这些组件。部署说明中区分软件测试与现场硬件验证。
