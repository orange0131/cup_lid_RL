# RPC image transport implementation plan

执行方式：本会话按 superpowers:executing-plans 实现。需求由 [spec](spec.md) 及用户交接确定；使用现有指定维护工作区，仅提交本任务文件。

## Task 1：有界无损图像流

- [x] 在 `lia-robots/tests/test_image_codec.py` 写参考链、逐像素恢复、缺失／尺寸变化／reset、坏包、内存边界测试并观察失败。
- [x] 新增 `rpc/image_codec.py`：ImageEncoder(cameras, options).encode(value)、reset()/close()；ImageDecoder(cameras).decode(value)、close()。只转换 Observation/StepResult 的 images。
- [x] `rpc/codec.py` 注册 EncodedImage wire 类型，pack/unpack 不保存帧状态。
- [x] 运行上述测试至通过。

## Task 2：会话与协商

- [x] 新增 `test_image_transport.py`，先验证缺失启用参数时失败。
- [x] 扩展 server/client 握手；`image_transport="raw"|"xor-zlib-v1"`，客户端 `image_compression_level=1`、`image_keyframe_interval=60`。服务器默认 raw，启用压缩后也接受 raw 客户端。
- [x] 编码推进与发送串行；编解码或发送失败关闭，保留未完成 Future 的错误通知。reset 成功回复前重置编码参考，关闭释放。
- [x] supervisor 转发扩展握手；daemon/worker/CLI 传递服务端允许模式。
- [x] 测试独立进程、并发回复、慢编码时停止、解码失败及断线停止、两会话隔离和重连；运行直接受影响的现有 RPC/robotd 测试。

## Task 3：基准、使用说明与版本

- [x] 新增离线脚本，支持合成和视频/预解码数组素材；同一序列 raw 与压缩比对完整消息及 WebSocket 帧字节、编解码和 step 延迟、CPU/RSS。
- [x] 测量 Isaac 录制与实拍通用运动素材，结果保存 `.lia/image-transport/`，不将仿真收益作为实机结论。
- [x] 更新包契约、quickstart、导航和受影响测试命令。只通过根 Pixi 环境运行，无新增运行依赖。
- [x] 格式/lint/diff/文档链接验证；完成独立代码审查及必要修复；提交本任务文件，交付 commit 和复现命令。

## Review focus

参考图不能被用户数组修改污染；相机缺失不能复用旧代次；未协商的编码对象不能泄漏上层；编码失败后不能继续使用推进的参考；stop 执行不得等待编码锁。以上分别纳入对应单元或会话测试。

## H.264 扩展

使用 brainstorming / codebase-design 核对已选方案，按 writing-plans / TDD / executing-plans 在当前维护工作区实现。

- [x] 先写 H.264 当前帧立即输出、画质、序号/代次、损坏码流、尺寸和内存边界测试并确认失败。
- [x] 新增 `rpc/h264_codec.py` 封装单相机 PyAV 编解码；扩展 `image_codec.py` 的参数协商与生命周期，保留已有 wire/raw 兼容。
- [x] 服务端/worker/daemon/CLI 增加显式 x264/nvenc 选择，客户端增加 quality，确认实际 encoder。扩展会话测试及可选 GPU 测试。
- [x] 通过根 Pixi 清单及锁文件加入 av 可选依赖。
- [x] 更新基准，离线实测软件与 GPU 编码，加入有损画质和初始 reset 延迟；更新受影响文档与命令。
- [x] 独立代码审查、修复、相关测试与格式检查；提交并交付实测报告。

## 能力发现与客户端选择

沿用 writing-plans / TDD / executing-plans；范围为现有RPC边界，不改编解码算法。

- [x] 新增能力协商测试，观察当前缺少允许列表/发现API时失败。
- [x] `rpc/image_negotiation.py` 封装服务端允许列表、能力探测和参数范围，新增同连接能力握手；client公开查询并选择。
- [x] daemon/worker/CLI转发多模式允许列表，保留旧握手兼容。
- [x] 运行新增协商、现有图像会话和受影响daemon/remote测试；独立审查、文档及本地提交。

## Codec 局部性重构

使用 codebase-design / refactor-code / writing-plans / executing-plans，按已确认方向执行。

- [x] 运行图像契约基线（含NVENC），保存XOR/H.264参考序列wire和RGB指纹。
- [x] 写仅注册新codec即可通过真实RPC、选项和生命周期的扩展测试，观察当前实现失败。
- [x] 提取wire/预算/codec契约、XOR实现和静态映射；H.264适配同一接口，移除公共流内的算法参考。
- [x] 协商、client/server和CLI消费codec定义，保留旧参数和wire，增加通用参数入口。
- [x] 验证指纹一致、相关测试及软件/NVENC回放，独立审查，更新实现契约文档并本地提交。
