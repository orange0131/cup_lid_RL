# Reward 迁移验证：2026-10-21

来源：`/home/descfly/ws/online RL` 的柠檬入杯评分器和修正后的两套标定。目标：`/home/descfly/ws/expo-ft`。

## 实现

- detector.py 导出 LemonInCupDetector 和 LemonRewardEvaluator，原检测器保留。
- 新增 lemon_reward.py、lemon_reward_tool.py，配置位于 configs/reward/。
- DroidEnv 支持可选 lemon_detector_config，reset 清空奖励终止状态；未配置时保持原行为。
- 缺失或非字典 image 字段不会导致评分崩溃；增加 guard_changed / motion_detected 诊断原因。视觉阈值未修改。
- 当前仓库未包含双 UR 驱动；通用评分器接入规范见 lemon_reward.md。未启动机器人、联网训练或修改 EXPO learner。

## 检查结果

19 项测试通过，包括：空杯确认、稳定入杯、杯外/遮挡/移动杯子、一次性奖励、重复帧、丢帧/时间戳异常、RGB 输入、超时和人工覆盖、分类器训练/加载、数据集隔离、完整环境 reset，以及真实客户端 RPC handler 的模拟请求。

RPC 测试执行仓库实际 handler 和环境类，替换机器人 SDK 与网络传输；不等于真机或公网联调。

用户视频 `飞书20261021-173449.mp4`：1280×800，10 FPS，共 299 帧；在新项目评分代码上回放，reward=1 仅出现于 29.2 秒，其余帧为 0。视频和逐帧结果在本地 `runs/lemon_reward/migration_20261021/`，该目录由 .gitignore 排除。

这条成功视频参与过杯口标定修正，属于开发验证，不是独立准确率测试。仍需独立成败视频；实时相机 key、RGB/BGR 和采集时间戳需由实际双 UR 环境匹配。

复现命令与完整接入方法见 [lemon_reward.md](lemon_reward.md)。
