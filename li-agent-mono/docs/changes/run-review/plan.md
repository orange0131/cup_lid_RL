# Run Review Implementation Plan

> 状态：首次 Run Review 的历史实施记录。下文 MCAP／Foxglove、旧前端文件和导出接口已被 Rerun 方案替代；当前产物与接口以配套 spec 为准。

**Goal:** 先复核旧 Run，再原生生成媒体，最后补齐新运行的诊断事件。

**Architecture:** 离线 review 模块消费通用 Record，集中维护摘要和事件索引。视频和 Foxglove 是独立导出实现，由关闭后的独立进程调用；领域事件由各自拥有者产生。

**Tech Stack:** Python、MCAP、NumPy、可选 PyAV，现有 HTTP 与原生 JavaScript 页面。

**Spec:** [Run Review](spec.md)

## Global Constraints

- 原始 MCAP 不变；未知证据不推断成功。
- 设备清理后才排空记录；后处理独立进程，不阻塞控制。
- 依赖统一根 Pixi 管理；测试使用局部 mock。
- 通用复核不依赖机器人、ROS 或具体 Policy。
- 不自动提交改动。

## Review Focus

- 旧记录缺少来源时钟、阶段结束或停止确认，保持未知。
- 截断文件只导出验证过的前缀，不冒充完整记录。
- 重建、并发读取和进程崩溃不产生看似成功的半成品。
- 多相机不同时间域、重复帧和长等待不得伪同步或缩短视频。
- 自动处理失败不得覆盖执行状态或延迟控制。

## Task 1: 摘要和事件

Files: 新增 `lia-workbench/lia_workbench/review.py`、`lia-workbench/tests/test_review.py`；修改 `record/mcap.py`、`history.py`、`cli.py`。

Interfaces: `build_review(directory, *, partial=False, videos=False, foxglove=False) -> dict`；`read_events(directory, *, offset=0, limit=50, event=None, stage=None) -> dict`。摘要保留 schema_version 与状态；事件保留 sequence、step、来源时间、事件数据。

- [x] 小型 Run 验证阶段未完成、结果分离、查询与 JSON CLI；先失败再实现。
- [x] 实现流式聚合、原子产物发布与分页事件查询。
- [x] 部分 MCAP 显式诊断和坏记录测试；普通读取继续严格。
- [x] 用旧完整 Run 验证摘要和事件，证据保存 `.lia/run-review/`。

## Task 2: 导出和展示

Files: 新增 `video.py`、`foxglove.py` 和对应测试；修改 `review.py`、`run.py`、`execution.py`、`history.py`、`server/http.py`、CLI、`lia-hub/web/{app.js,index.html,style.css}`、包元数据和根 Pixi。

Interfaces: 导出函数消费 Run 路径、输出目录并返回产物描述；`start_review(directory, **options)` 启动独立进程。HTTP 查询摘要、事件和受限产物，视频支持 Range。

- [x] 非均匀帧视频和标准 Foxglove schema 测试；实现导出、时间映射与独立生成状态。
- [x] 自动处理生命周期测试覆盖慢处理、失败与最终 execution 状态；实现关闭后启动。
- [x] HTTP 安全访问／Range 与历史页面测试；实现摘要、事件、曲线、视频定位和下载。
- [x] 用旧 Run 导出真实视频及 Foxglove，核对时长和相机，浏览器验收。

## Task 3: 新运行诊断

Files: 修改 `integrations/inspect.py`、`experiments/lemon_cut.py`、`lia-policies/lia_policies/lemon_cut/{policy.py,perception.py}` 及直接相关测试。

Interfaces: 保留已有事件回调；操作事件含 operation_id、开始／完成／错误、duration_seconds；Inspect 事件含 env_step、前后观测关联、审批前后动作。

- [x] mock 验证下发失败仍有 attempt/error，审批前后和时间关联正确。
- [x] 实现控制器／动作／规划／感知事件与配置资源身份。
- [x] 按 diff 运行相关测试，更新包说明和架构中受影响契约。
- [x] 独立最终审查并修复，逐条审计 spec 验收条件。
