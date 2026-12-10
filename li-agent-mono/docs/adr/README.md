# 架构决策记录

Architecture Decision Record（ADR）记录一项关键架构选择、它面对的问题、备选方案和取舍。这里保存选择的理由，帮助后续设计判断哪些条件仍然成立。

## 命名与状态

文件使用 `NNNN-decision-slug.md`：四位递增编号，加上表达决策的英文短语，例如 `0001-keep-teleop-control-local.md`。正文标题使用相同编号，可用中文说明决策。

编号按记录顺序分配，不表示重要程度或架构层级；已经分配的编号不复用，文件名不随实现调整而改动。日期放正文，补录已有设计时使用“记录日期”，不推定最初决策日期。

状态使用 `proposed`（待定）、`accepted`（已接受）、`deprecated`（不再适用）或 `superseded by ADR-NNNN`（被替代）。`accepted` 表示接受这一架构选择，不表示所有接入或部署均已实现、验证。

已接受的决策可以修正文句和事实错误。实质改变选择时新增 ADR，在旧文标记替代关系，并在新文说明替代哪项决策及条件为何变化。

## 写作边界

一篇围绕一个可独立重新评估的选择。优先记录逆转成本较高、有真实取舍、缺少背景就容易被误改的决策；普通实现细节留在所属包文档。

正文采用简短的“背景、决策、备选方案与取舍”结构，并标注状态和日期。备选方案用于说明选择的代价；没有证据时，不声称它们经过历史评审或实测。

ADR 不维护完整 API、配置、支持设备清单、部署命令、测试结果或迁移进度。具体接口由所属包维护；正文只保留支撑决策的必要引用。实现变化但架构选择仍成立时，无需同步改写 ADR。

## 决策索引

| 编号 | 决策 | 状态 |
| --- | --- | --- |
| 0001 | [Teleop 保留本地控制链路](0001-keep-teleop-control-local.md) | accepted |
| 0002 | [以 Embodiment 作为机器人装配边界](0002-use-embodiment-as-robot-boundary.md) | accepted |
| 0003 | [分离本体托管与实验执行](0003-separate-robot-hosting-from-experiments.md) | accepted |
| 0004 | [使用普通 Python 组合实验](0004-compose-experiments-in-python.md) | accepted |
| 0005 | [记录 SDK 独立于机器人与实验执行](0005-keep-recording-independent.md) | accepted |
| 0006 | [使用可独立读取的 MCAP 持久化 Run 记录](0006-persist-runs-as-self-contained-mcap.md) | superseded by ADR-0009 |
| 0007 | [分离运动计算与设备执行](0007-separate-planning-from-execution.md) | accepted |
| 0008 | [记录消费者不得反向阻塞控制](0008-isolate-recording-from-control.md) | accepted |
| 0009 | [使用原生 Rerun 统一记录与复核](0009-use-native-rerun-recordings.md) | accepted |
