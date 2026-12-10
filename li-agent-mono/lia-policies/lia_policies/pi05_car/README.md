# Pi05-car Policy

`lia_policies.pi05_car` 提供 Inspect Policy、薄 websocket 客户端和外部模型服务入口。Policy 不导入机器人或 Workbench；实验装配、记录与复核由调用方负责。

## 模型契约

`Pi05CarConfig` 要求调用方显式给出 checkpoint 引用、manifest 与 normalization 的 SHA-256、`model_action_hz` 和 `replan_interval`。默认模型配置为 `pi05_fr3_wuji`。Policy 核对服务端模型身份、54 维绝对关节位置、50 步 horizon、模型时间轴、warmup 状态和硬件输出关闭状态。兼容性取决于观测和动作契约，不绑定机器人名称或实例 ID。

默认本体侧顺序为左臂 7、右臂 7、左手 20、右手 20；模型侧为左臂、左手、右臂、右手。适配器按 `action_space.semantics.dim_labels` 验证关节集合并双向重排，观测状态须使用同一顺序；显式转换模型 `left/right_fr3_joint*` 与本体 `left/right_fr3v2_joint*` 别名。返回完整 50 步 chunk，由 Inspect Controller 按配置的重规划间隔消费；模型频率和本体执行频率分别声明，不表示自动重采样。

三路图像为 `cam0`、`cam1`、`cam2` 的非空 HWC uint8 RGB，分别对应头部、左腕和右腕。Policy 要求 state 与图像来源时间跨度不超过 80 ms。模型服务 launcher 使用模型的 224×224 resize／pad 预处理，本体保留原生图像尺寸。

## 与当前本体的差异

配置默认 `state_key="joint_position"`，当前本体提供 `joint_pos`；适配时需显式选择正确字段。此外，Policy 要求 state field 的 unit 为单个 `rad`，当前本体用分组单位描述。不能只改字段名就声称能接入当前本体。默认本体控制频率和模型频率也须分别确认。

调用方可注入实现 `get_server_metadata()`、`infer(request)`、`reset()` 的客户端，或使用 `Pi05WebsocketClient(uri, timeout_s=...)`。后者限制连接及接收等待时间；调用方在结束时调用 `close()`。

源码入口：`client.py` 定义 Policy 与 websocket 客户端，`protocol.py` 定义模型契约和名称映射，`server.py` 装配外部模型服务。包入口导出 `Pi05CarPolicy`、`Pi05CarConfig`、`Pi05WebsocketClient` 和两个映射函数；细节常量从 `protocol` 导入。
