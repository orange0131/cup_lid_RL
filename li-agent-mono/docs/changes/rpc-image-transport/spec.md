# RPC observation 帧间传输

实现步骤见 [计划](plan.md)。

目标：降低 robotd → 客户端 RGB 带宽，保持 Observation、StepResult、来源时间、动作关联和逐帧立即返回。仅修改 lia-robots，不连接真机，不改落盘格式。

初版选择无损 `xor-zlib-v1`：RGB 与上一帧 XOR 后用标准库 zlib 压缩；关键帧独立压缩。压缩比不佳时单帧使用原始像素作为新参考。H.264 有更强的运动补偿，但增加部署依赖、像素转换和解码资源边界；JPEG 无帧间状态。初版不缩放、不抽帧，不引入有损配置。

RPC v2 的 raw 握手保持原样。可选 `image_transport` 握手参数为 codec、level、keyframe_interval，服务器必须显式允许，原样确认；旧服务拒绝扩展，不隐式降级。逐相机 wire 包含版本化 codec、generation、sequence、kind、shape、校验和、payload；相机身份来自 images 的键。编码只处理描述中的 RGB，相同时间戳仍按实际像素编码，其他数值数组及单通道传感器保持原语义。

每连接独立管理参考。重复 reset、尺寸变化及缺失后恢复产生新 generation、sequence 0。非首帧必须连续；关键帧也不能跳过序号。每帧输出只依赖当前和上一帧。客户端返回数组与参考存储不共享可变内存。失败终止会话并沿用停止机制，不重放 step。

编码、打包、发送在每连接同一临界区执行；pending 请求最多 8 条，读线程最多 4 条；控制停止执行与编码锁独立。最大 32 相机、4096 单边、16 MiB/图像、32 MiB/观测 RGB 及参考；载荷不得超过原图字节，解压输出限制为声明大小 + 1，检查完整压缩流和 CRC32。限制不能证明不受认证客户端的多连接资源消耗影响。

验收：单元测试流状态和恶意载荷；独立进程 54D/三相机 reset/step/stop/close；raw/拒绝协商、并发读与回复、断线停止；同序列完整消息字节、编解码和往返分位延迟、CPU/RSS。分别标明合成、Isaac 录制、实拍通用运动素材；本机 loopback 不代表实际 robotd → GPU 链路。

## H.264 低延迟扩展

用户选择 H.264，优化闭环带宽与时延。新增 `h264-v1`，服务端 `image_encoder=x264|nvenc` 显式选择软件或 GPU；不自动切换。客户端请求 `image_quality=23`（0–51，x264 CRF / NVENC QP），服务端确认实际 encoder。RGB 转为 YUV420 编码并恢复 RGB，属于有损模式；要求偶数宽高，不缩放或抽帧。

每相机维护 PyAV/FFmpeg codec context，单线程、无 B 帧、无 lookahead。一个当前输入必须产生一个完整 Annex B access unit，解码必须立即产生一帧，否则关闭会话。重用 RPC 代次、序号、reset、缺失/尺寸变化、发送队列及失败停止机制；关闭时释放 codec context。H.264 的 CRC32 校验压缩载荷，不能要求恢复像素等于源图。

解码设置 FFmpeg `max_pixels`（宽按 64、高按 16 对齐）、`err_detect=explode`、单线程；逐帧验证尺寸/像素格式/关键帧/损坏标志，限制码流载荷为声明 RGB 字节数加 64 KiB，沿用总像素与相机数量上限。H.264 内部参考与临时缓冲单独计入内存，不声称仅持有一张 RGB 参考。

PyAV 声明为 `lia-robots[h264]` 可选依赖，联合 `remote` 使用，根 Pixi 默认测试环境明确启用。CPU 软件路径必须覆盖完整离线测试；GPU 能力及性能通过本机录制素材测试。基准分别报告 raw、zlib、软件 H.264、NVENC 的完整 wire bytes、时延、CPU/RSS、PSNR/误差和抽样图；不把本机结果外推为 robotd 实机表现。

## 能力发现与客户端选择

用户要求服务端提供可选能力列表，由连接方选择编码格式。服务端新增 `image_transports` 允许列表，始终保留 raw；默认配置及旧单值 `image_transport` 保持兼容。客户端选择 codec/质量/关键帧间隔，x264/NVENC 后端由发送端配置并公布。

采用同连接的能力响应→客户端选择→服务端确认；单独查询再重新连接有能力过时窗口，直接将客户端偏好交给服务端决定不符合此次客户端选择的目标。新增能力探测 hello：`image_transport={"negotiate":1}`，返回 version/robot_id/image_capabilities；客户端再发送仅含 image_transport options 的消息，服务端验证后发送既有 description。旧 raw 和旧直接指定压缩模式握手仍接受；不自动降级、不重连重试动作。

能力列表包含 codec、可配置范围、H.264 encoder/像素格式/偶数尺寸约束及probed_shapes。H.264 可用性由 worker 首次查询时按声明 RGB 相机的不同尺寸用合成像素初始化及编码探测、释放后缓存（无 RGB 声明时用192×144探测）；失败不公布该能力，raw/zlib 不受影响。探测不调用本体 reset/step/get_observation，不取得控制权，不代表硬件以后不会资源耗尽。

公开 `get_image_capabilities(endpoint, robot_id=...)` 只查询后关闭；新压缩 connect 在同连接内完成发现及选择，保存能力列表。旧 raw connect 继续原握手。CLI 新增多值 `--image-transports`，与旧单值参数互斥。不会增加逐帧往返；初始化探测时间属于连接阶段。

验收：多 codec 同服务不同连接；能力查询无设备副作用；不可用后端从列表排除；非法选择、畸形能力和未确认选择拒绝；旧 raw/旧压缩 wire兼容；daemon透传二阶段握手；NVENC探测及实际编码分别检查。

## Codec 实现的局部性

按用户确认的方向收拢算法知识：RPC 会话管理协商、请求关联、发送及失败；图像流管理相机上下文的创建/释放、尺寸、代次、序号和总资源预算；codec 管理自己的参数/能力/探测、载荷边界、参考帧、关键帧、校验和编解码。注册表采用显式静态映射，不做动态插件加载。

保留 v2 raw/压缩 wire 格式、旧参数名、能力列表、校验/错误关闭和当前帧立即输出语义。新增通用 `image_options` 字典承载 codec 参数，旧 level/quality/interval 参数继续作为兼容入口。服务端把完整已确认选项传给图像流，无需拆解算法参数；后端枚举及能力确认从 codec 定义派生。各 codec 独立选择支持的服务端偏好后端或自身默认后端，公布、探测、确认和实际创建保持一致；探测失败不尝试另一个后端。

实现分布：`image_format.py` 为 wire、预算和 codec 最小契约；`image_codecs.py` 为静态映射及选项入口；`xor_codec.py`/`h264_codec.py` 持有算法实现；`image_codec.py` 仅维护图像流生命周期；`image_negotiation.py` 仅组合已注册定义完成协商。XOR 与 H.264 都通过相同工厂创建每相机 encoder/decoder，encode 当前帧返回载荷，decode 当前载荷返回 RGB uint8，不允许延迟 flush。

验收以测试 codec 为扩展证据：只提供实现和注册项，含一个现有算法没有的参数，经真实能力协商、两连接、reset、尺寸/缺失变化、失败关闭和回收，不修改RPC/图像流/H.264。现有 codec 的参考序列在重构前后比较 wire及恢复像素指纹，运行对应单元/会话/daemon检查；不引入正式JPEG或新网络transport。
