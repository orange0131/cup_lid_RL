# Recording Isolation Implementation Plan

> 状态：初次隔离实现的历史计划。下文 MCAP、单条 8 MiB 和旧文件名记录当时方案；当前 RRD、Run／Recorder 默认容量及预览职责以配套 spec 为准。

**Goal:** 记录消费者不再反向阻塞现有控制执行。
**Architecture:** 预分配共享缓冲交接快照，小型非阻塞消息描述记录；独立进程编码、预览与持久化。保留 Recorder/Run 的小接口和 MCAP 格式。
**Tech Stack:** Python 标准库 mmap、Unix socket、subprocess，现有 NumPy、MessagePack、MCAP。
**Spec:** [控制与记录隔离](spec.md)

## Global Constraints

- 不新增环境或第三方依赖；保留既有未提交修改。
- 默认容量 64 MiB、单条 8 MiB、256 条在途；结构上限 64 KiB、4096 个值、32 层。
- 启动限时 10 秒，关闭默认限时 5 秒；Linux 运行环境。
- 满载或故障显式报错，实验先清理设备再等待记录关闭。

## Review Focus

- 环形缓冲回绕与小记录不能破坏次序或容量。
- 大数组、非连续数组、嵌套元数据与输入复用。
- 消费者持锁、挂起、退出、写盘错误与父进程丢失。
- close 被中断后仍有清理所有者，原始退出结果不丢失。
- SDK 直接脚本、Workbench 的 daemon 实验进程与预览隔离。

### Task 1: 有界共享快照与独立记录进程

**Files:** `lia-workbench/lia_workbench/record/_snapshot.py`、`_worker.py`、`mcap.py`；`lia-workbench/tests/test_recording.py`。
**Interfaces:** 保留 `Recorder.log/close`；构造增加 `max_record_bytes`、`max_pending_records`、`close_timeout_s`；内部提供快照准备、复制和解码。

- [x] 添加消费者挂起、失败、有界关闭、快照及容量回绕测试，观察旧实现失败。
- [x] 实现共享缓冲和独立 worker，保持现有持久格式及完整文件发布条件。
- [x] 运行 `pixi run --locked -e recording python -m pytest lia-workbench/tests/test_recording.py -q`，要求通过。

### Task 2: Run、实验生命周期与预览接入

**Files:** `lia-workbench/lia_workbench/run.py`、`execution.py`、`_live.py`（如需）；`tests/test_run.py`、`test_execution.py`。
**Interfaces:** Run 传递记录限制；预览由 worker 创建；当前控制调用路径自动使用新 Recorder。

- [x] 添加设备清理顺序、预览隔离与子进程可启动测试。
- [x] 移出 Run 的预览线程，控制侧获取生产锁不得等待关闭；保留异常清理和自动退出语义。
- [x] 运行修改行为对应的 recording、run、execution、history 与 Inspect 适配测试。

### Task 3: 文档、负载验收与审查

**Files:** ADR 索引、`docs/architecture.md`、`lia-workbench/README.md`、本任务材料；测量产物放 `.lia/recording-isolation/`。

- [x] 更新实际职责和参数说明，补充对 ADR-0001 的普遍约束说明。
- [x] 使用三相机大小的观测测量提交和 30 Hz 循环；检查源码中没有同步完整编码或回退写盘。
- [x] 完成针对性审查、文档链接和 `git diff --check`；不自动提交已有改动。
