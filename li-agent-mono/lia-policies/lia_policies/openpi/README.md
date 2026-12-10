# OpenPI Policy

`LiberoPolicy` 使用官方 websocket client 向独立模型服务发送双 RGB 图像、实测 8 维状态和任务指令，接收真实模型产生的 7 维 action chunk。`LiberoConfig` 区分 checkpoint、训练配置与每次采用的 chunk 长度。客户端不生成替代动作；失败或非有限输出直接报告并保留证据。

当前配置为官方 `gs://openpi-assets/checkpoints/pi05_libero/`。客户端和模型服务源代码固定在 [OpenPI 215abfb](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)，模型服务使用该提交的 `uv.lock`。OpenPI 代码为 Apache-2.0，Gemma 衍生部分适用上游 `LICENSE_GEMMA.txt`；不将全部模型权重称为无条件 MIT/Apache 软件。

输入图像为训练相机约定下的 uint8 RGB；客户端使用官方 `image_tools` 调整为 224×224。状态遵循上游观测器：XYZ 来自世界坐标 `gripper0_grip_site`，axis-angle 来自 `robot0_right_hand`，另有两个有符号的原生夹爪坐标。完整 checkpoint 输出原样保留，选用动作转换为 float32；物理单位转换、归一化边界和夹爪驱动由 Embodiment/设备适配器负责。

`on_inference` 记录 inference_id、输入、完整输出、来源采样时刻、推理耗时及 checkpoint 身份。每个返回 Action 关联 inference_id 和 chunk_index。回调由调用方注入；当前没有可用的 Workbench Journal 实现。

核心 Policy 仍可由满足依赖和输入契约的外部 Inspect 调用方组合；本仓库的 LIBERO rollout／worker 依赖已删除的 Workbench 记录和本地传输。旧 `workbench`、`isaac-vla` 环境及部署任务已移除，完整链路尚不可运行。模型服务与 Isaac 的 NumPy 依赖分别管理，恢复集成时不能简单混装。

`tools/setup_sources.py --checkout /path/to/openpi` 仅检查本地固定版本 OpenPI 源码；显式 `--download` 才获取缺失 checkout。仿真资产由 `lia-sim/tools/setup_libero_sources.py` 准备，模型服务通过 `--checkpoint` 使用已下载的本地权重及 receipt。资源准备与实际运行分开。
