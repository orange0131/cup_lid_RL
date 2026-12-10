# Agnes 观察适配

此目录是独立、可选的 Node 观察进程。它通过官方 `@agnes/sdk` 订阅部署方明确选择的 Agnes session，将公开事件转换后发送到独立 HTTP `POST /api/monitor/events`。Python 核心、机器人、记录和前端不导入 Agnes 协议或 SDK。

适配器只连接已有 Unix socket 或 WebSocket endpoint，不创建或加载 session、不提交 prompt、不调用模型、不处理机器人控制或续期。关闭观察进程只关闭 SDK 客户端。生产配置不支持会启动子进程的 stdio transport。

## 官方版本与接口

兼容版本固定为 [Agnes revision `98bc11572ba162bcdf6ce2b29612a44508faf951`](https://github.com/AgnesAI-Labs/agnes-harness/tree/98bc11572ba162bcdf6ce2b29612a44508faf951)。`loadSdk()` 检查该 revision 及已跟踪源码未修改，再通过包的 `exports` 解析 SDK 与上游锁定的 TypeScript loader，不导入内部源码路径。上游 SDK 是私有 workspace 包，不能以发布版 `0.0.0` 代替 revision。

依赖由根 Pixi `agnes` 环境及 `agnes-sdk-install` task 管理，使用 Node ≥24.10、pnpm 10.34.5 和上游 frozen lock；本目录不维护另一套安装环境。`probe.mjs` 验证真实包导出、客户端构造与公开 Session 方法，不连接服务；`tests/sdk.test.mjs` 使用真实 SDK 和合成 transport 验证订阅与重连，这两者都不证明真实 Agnes 会话或模型已验收。

`openSdkSession()` 使用 `client.session.attach()` 和 `Session.events()`。先以空事件过滤器获得受 SDK 管理的 handle，再由 iterator 安装监听器并请求回放，避免初次 attach 在监听器建立前丢失历史。SDK journal 为独立内存实例，不读取用户 journal、不重传用户 pending commands。SDK 管理已建立连接的重连；本地 checkpoint 用于观察进程重启。

## 事件映射

| Agnes 公开事件 | 通用类型与内容 |
| --- | --- |
| `session/start`、`turn/start`、`turn/end` | `task.status`；已开始、运行中及来源明确的终止／等待状态 |
| `plan.items` | `task.progress`；公开计划项，保留原始项状态，不推断百分比 |
| `approval/asked` | `task.status`，`waiting_approval` |
| `tool/call` | `tool.started`；工具名、过滤后的参数、`tool_call_id` |
| `tool/result` | `tool.completed` 或 `tool.failed`；公开文本／结构化结果及显式关联 |
| `assistant/message` | 仅公开 `text`；`end_turn` 为 `task.result`，其他为 `task.progress` |
| 其他事件 | `source.event`；仅保留来源类型，不更新通用任务状态 |

`thinking`、原始 `assistant/output`、请求内容和用户消息不输出。敏感结构化字段与 JSON 文本中的凭据字段会被过滤，Bearer 文本会被遮盖；自由文本不能保证识别任意秘密，部署方仍须限定 session 可见范围。

每个信封严格使用 `schema_version: 1`、固定 `source: agnes`、`source_instance_id`、`source_session_id`、原始 ledger `source_event_id`、`type`、`timestamp`、`correlation`、`data`、`extensions`，并带原始整数 `source_sequence`。缺少来源时间时为 `null`。来源扩展只放入 `extensions.agnes`，不将来源数据伪装成 Lia 原生动作／停止事件。

`turn/start` 的 `turn_id` 使用上游定义的该行序号。其他行不复制连接级 `_meta.promptTurnId`：此 revision 从 turn 中段重连时可能将它变为 `0`，放入信封会让同一 ledger ID 的重传产生内容冲突。缺失关联保留未知。

工具结果中完整 JSON 对象或 `structured` 根对象的 `call_id`、控制 `session_id`、`operation_id`、`recording_id` 提供显式 Lia 关联；至少须存在 `call_id`，不同结果块的冲突关联会被标记并省略。参数、时间、工具名及 Agnes `toolUseId` 不用于猜测 Lia 身份。迟到结果保留原 `tool_call_id` 并补充自己的关联，已发送的 `tool.started` 不改写，消费者按工具身份组合调用链。

固定 revision 的 MCP 桥只持久化 `content` 与 `isError`，不保留 MCP `structuredContent`。Lia MCP 工具必须同时提供包含关联字段的完整 JSON 文本；被上游截断或转换成非 JSON 的文本不会产生猜测关联。

## 发送、回执与游标

发送格式为 `{ "events": [...] }`。默认单批最多 64 条／256 KiB，超限拆批；单条超大失败。批内相同身份相同内容合并，相同身份不同内容直接冲突。HTTP 409 不重试覆盖，413 递归拆批，503 和发送阶段的网络中断以相同序列化内容重试，默认最多八次。认证失败、无效回执及单条超大均停止进程并保留旧 checkpoint。

回执的 `accepted` 和 `duplicates` 是四字段事件身份对象：`source`、`source_instance_id`、`source_session_id`、`source_event_id`。两者必须恰好覆盖本批，且 `persisted` 为布尔值、`cursor` 为非负整数。HTTP 接收端的 cursor 与 Agnes 来源 cursor 分开，接纳不代表持久记录已落盘。

仅在整批确认后推进连续来源序号；乱序行不会越过缺口，过滤掉的私有行仍计入来源游标。checkpoint 绑定实例、session 和监控目标，写入临时文件后原子替换。关闭时未确认的批次由下次来源回放重发；SDK 报告来源历史缺口、无效事件或永久拒绝时停止，不把缺口冒充连续历史。

checkpoint 记录的是接纳位置，不是持久化水位。若监控接收端丢失已接纳的易失状态，须由部署方在停止观察后使用新的 checkpoint 目录重新回放可用来源历史；适配器不宣称跨监控重启的无损交付。来源保留窗口外的历史不能由适配器恢复。

## 配置与入口

[config.example.json](config.example.json) 展示配置结构；占位 socket、session 和凭据文件必须替换为部署方明确选择的值。相对文件路径相对于配置文件目录解析。`source_instance_id` 须跨重连保持稳定，`sessions` 是非空显式白名单。凭据只接受文件引用，不允许 URL 内嵌凭据，不写入通用信封或 checkpoint。

`agnes.auth` 支持 Unix `local`，以及从 `token_file` 读取的 `jwt`、`source-auth`、`portal-identity`。JWT 每次认证读取文件，监控 Bearer 每次 HTTP 尝试读取文件。非 loopback 的监控连接要求 HTTPS，Agnes WebSocket 要求 WSS。

`cli.mjs` 接受一个 JSON 配置文件；`--help` 只显示参数。它向标准错误输出连接／重连／接纳状态，接纳状态明确带 `persisted:false`，失败返回非零。`mapping.mjs` 负责纯转换，`delivery.mjs` 负责 HTTP，`observer.mjs` 负责批次及 checkpoint，`sdk.mjs` 是唯一 SDK 装配边界。启动场景由仓库 quickstart 维护。
