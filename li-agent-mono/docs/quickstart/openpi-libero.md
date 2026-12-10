# OpenPI / LIBERO Panda 接入状态

核心 `LiberoPolicy`、模型准备工具和 `lia_sim.libero_isaac` 源码保留。当前没有完整测评入口：`lia_libero.rollout`、worker、review 依赖已删除的 Workbench record／transport／runtime 旧接口；通用记录 SDK 不兼容这些接口，旧 `workbench` 和 `isaac-vla` 环境不再定义。安装清单中的 CLI 不构成当前可运行证明。

sim 目标仍是原始 Panda、双 RGB、OSC 动作和 LIBERO Task；没有对应真机适配器。模型／机器人动作契约见 [OpenPI Policy](../../lia-policies/lia_policies/openpi/README.md)与 [LIBERO adapter](../../lia-benchmarks/libero/README.md)。

## 保留的准备工具与来源

`lia-policies/lia_policies/openpi/tools/setup_sources.py` 检查固定 OpenPI checkout，`download_checkpoint.py` 校验／下载权重；`python -m lia_policies.openpi.server` 在外部模型环境装配服务。`lia-sim/tools/setup_libero_sources.py` 和 `import_libero_scene.py` 准备静态场景。工具各自的 `--help` 和源文件定义参数，不能据此推断旧 rollout 环境已恢复。

| 构件 | 固定版本 | 来源与许可 |
| --- | --- | --- |
| OpenPI 模型配置与服务端源码 | `215abfb217dbac7d5f1273282331b9b1866c0479` | [Physical Intelligence](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)，Apache-2.0；Gemma 衍生部分保留 `LICENSE_GEMMA.txt` |
| `pi05_libero` checkpoint | 官方 GCS 的固定 object generation/hash receipt | `gs://openpi-assets/checkpoints/pi05_libero/`；模型适用上游条款 |
| LIBERO 静态资源 | `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c` | OpenPI 固定 submodule，代码 MIT；数据/资源遵守各自上游声明 |
| robosuite Panda 模型及 OSC 执行语义 | `fbee5844ff5632f5b5698e204ec5357ca50be0df` (`v1.4.0`) | [robosuite](https://github.com/ARISE-Initiative/robosuite/tree/fbee5844ff5632f5b5698e204ec5357ca50be0df)，MIT；这里只提供设备执行和静态模型，不提供任务 Policy |
| 任务完整模型、初始 qpos 与 goal | `5f3ec0185d2d3bcb59d53b0bd1f5b0f8a6f2ce14` | [RoboVerse](https://github.com/RoboVerseOrg/RoboVerse/tree/5f3ec0185d2d3bcb59d53b0bd1f5b0f8a6f2ce14)，Apache-2.0；仅使用 `native_bundles/goal__put_the_bowl_on_the_plate` 静态内容 |
| GPU 仿真 | Isaac Sim `6.1.0.0` | NVIDIA 原生运行时，适用 Isaac 条款；并非将整个运行时称作开源软件 |

## 恢复运行的条件

需要将记录迁移到通用 SDK、恢复本地进程传输，重新组合 Inspect、Policy、仿真 worker 和执行清理，并处理模型客户端与 Isaac 的 NumPy 依赖隔离。随后分别验收模型推理、实际控制区间、Task 判定、相机、取消和停止。
