# Observation 图像传输

Lia RPC 可在 robotd worker 发出 Observation 前压缩 RGB 图像，在 RemoteEmbodiment 完成调用前恢复 HWC、RGB、uint8 数组。模型、reward 和 replay 继续消费同一份恢复后的观测；非图像 state、时间戳、相机键、clock_id 和 StepResult 元数据原样传递。不改变图像尺寸、采样频率或记录格式。

## 配置与兼容

服务端 `EmbodimentServer`、`RobotDaemon` 用 `image_transports=["xor-zlib-v1", "h264-v1"]` 配置允许列表，raw 始终可用。CLI 对应 `daemon run --image-transports xor-zlib-v1 h264-v1`。未配置时只允许 raw；旧单值 `image_transport` / `--image-transport` 仍支持，与多值参数互斥。设置作用于该 daemon 创建的所有 worker，连接各自选择模式。

H.264 的 `image_encoder="x264"`（默认软件）或 `"nvenc"`（NVIDIA 硬件）由发送端选择，CLI 使用 `--image-encoder`。两者产生相同传输 codec `h264-v1`；客户端选择格式和参数，服务端公布并确认实际编码后端。注册其他 codec 后，该设置作为后端偏好：支持它的 codec 使用它，其余使用各自声明的默认后端。每项只探测已选后端，探测失败不尝试其他后端。

`get_image_capabilities(endpoint, robot_id=..., timeout_s=..., heartbeat_s=..., ssl_context=..., token=...)` 返回允许且通过可用性探测的能力列表；支持与 connect 相同的连接选项。只查询后关闭，不 reset、读设备或取得控制权。每项包含 `codec`；压缩项包含 `keyframe_interval` 范围，XOR/zlib 包含 `level` 范围，H.264 包含 `quality` 范围、`encoder`、`pixel_format="yuv420p"`、宽高偶数约束和 `probed_shapes`。

worker 首次查询按声明 RGB 相机的不同尺寸，用合成像素逐一初始化并编码，全部成功才公布 H.264；没有 RGB 声明时用 192×144 探测后端。探测遵循像素预算并及时释放编码器，结果在 worker 生命周期内缓存。依赖、GPU、驱动或声明尺寸不可用时不公布该项，raw/zlib 不受影响。探测不是资源预留；后续显存不足或观测尺寸变化仍可能使实际编码失败，沿用关闭会话的规则。探测开销在连接阶段，不增加每帧往返。

客户端 `connect()` / `RemoteEmbodiment()` 参数：

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `image_transport` | `"raw"` | `raw`、`xor-zlib-v1` 或 `h264-v1` |
| `image_options` | `None` | 所选 codec 的参数字典；显式条目覆盖下列兼容参数，其余使用该 codec 的默认值 |
| `image_quality` | `23` | H.264 的 x264 CRF / NVENC QP，整数 0–51，越小画质越高；两后端同值不代表相同画质或码率 |
| `image_compression_level` | `1` | 仅用于 XOR/zlib 的级别 0–9，整数；0 关闭 zlib 压缩，主要用于诊断 |
| `image_keyframe_interval` | `60` | 每相机每 1–10000 次传输一个独立帧；1 为逐帧基线 |

`image_compression_level`、`image_quality`、`image_keyframe_interval` 保留为现有 codec 的兼容参数；新 codec 使用 `image_options`，不会继承这些算法的默认值。H.264 的通用写法为 `image_options={"quality": 23, "keyframe_interval": 60}`。未知参数拒绝，参数定义和默认值由所选 codec 提供。

压缩连接先在同一连接取得能力列表，再提交选择，收到服务端确认后才开放普通 RPC。单独查询后的 connect 会重新协商，不信任之前连接缓存的能力。`client.image_capabilities` 保存本次列表；默认 raw 沿用原握手，此属性为 `None`。`client.image_transport` 表示已协商模式，`client.image_encoder` 表示服务端确认的编码后端；没有后端选择的模式为 `None`。压缩参数由客户端请求，服务端校验后原样确认；不支持或未开启时报错，不自动回退。要使用 raw，调用方显式选择 raw 后重新连接，不重放结果未知的动作。

| 客户端 | 服务端 | 行为 |
| --- | --- | --- |
| 原 v2 / 新 raw | 原 v2 / 新 raw / 新压缩开启 | 原 v2 raw 握手、数组语义 |
| 新压缩 | 新能力协商服务端 | 能力列表 → 客户端选择 → 服务端确认，启用逐相机参考 |
| 旧直接选择压缩的客户端 | 新能力协商服务端 | 校验能力并沿用原 description 确认 |
| 新压缩／能力查询 | 不支持能力发现的旧服务端 | 拒绝；客户端不隐式降级 |
| 新压缩 | 能力列表不包含所需模式 | 在创建控制会话前拒绝 |
| v1 | v2 | 原有版本检查拒绝 |

raw 和 XOR/zlib 使用 `lia-robots[remote]` 的依赖及标准库。H.264 两端需要 `lia-robots[remote,h264]`（PyAV 17.1–17.x）及带对应 codec 的 FFmpeg；根 Pixi 已锁定依赖。NVENC 还要求 robotd 主机具有支持 H.264 编码的 NVIDIA GPU、兼容驱动及 FFmpeg `h264_nvenc`。GPU 消费端的 GPU 不能代替 robotd 主机上的编码硬件；当前解码使用 CPU。后端不可用时报错并关闭连接，不自动切换软件编码。两端须安装包含此扩展的同一源码 revision；不要只更新 EXPO-FT vendor 文件。部署和双端示例见 [启用流程](../../docs/quickstart/image-transport.md)。

## 帧与生命周期

`xor-zlib-v1` 对当前 RGB 与上一份已发送 RGB 做逐字节 XOR，然后以独立 zlib 流压缩。起始帧及周期关键帧直接压缩 RGB。压缩载荷不小于原图时，当前图以 raw 像素作为独立帧发送，仍建立下一帧参考。无有损色彩转换、B 帧、未来帧等待或延迟 flush；高噪声及快速全画面运动可能几乎没有带宽收益。

`h264-v1` 使用运动补偿的 H.264 帧间编码。x264 使用 ultrafast/zerolatency，NVENC 使用 p1/ull；均关闭 B 帧和 lookahead，限制编码线程，一个当前输入必须立即产生一个 access unit，客户端必须立即解出当前帧。起始帧及周期帧为独立关键帧，无未来 observation 等待或延迟 flush。初始化编解码上下文的开销计入第一次观测；reset、重新连接、相机重新出现或尺寸变化会重新初始化，NVENC 的初始化可能明显慢于稳定逐帧编码。

H.264 经过 RGB → YUV420 → RGB，属于有损传输，`image_quality=0` 也不保证 RGB 逐像素一致。要求偶数宽高，不自动补边或缩放；需要像素精确恢复时选择 raw 或 XOR/zlib。返回接口保持 RGB uint8，但模型／reward 对画质变化的适应性需要任务侧验证。

状态只属于连接内的相机名，来自 `info.observation_space.cameras`。RGB 相机在每次 observation 独立推进传输序号，不以 RPC id 或 image_time 当帧号；重复源时间戳不会跳过像素编码。其他声明的单通道图像和数值数组保留原传输。新增未声明相机拒绝，动态 RGB 尺寸在上限内允许并重建参考。

成功 reset 的回复清空该连接参考；重复 reset、尺寸变化及相机缺失后重新出现都产生新 generation、sequence 0。缺失的相机释放像素参考，保留有界身份计数；连接关闭释放全部状态。旁观连接使用自身参考；其他连接 reset 不会混用其参考，旁观者的后续观测仍按自己的序号恢复。

wire 图像携带版本化 codec、generation、sequence、kind、shape、CRC32 和二进制载荷，相机身份由 images 的键提供。客户端检查代次、连续序号（包括周期关键帧）、参考形状、完整 zlib 流及恢复像素的 CRC32；H.264 的 CRC32 校验压缩载荷，并核对输出帧数、PTS、尺寸、像素格式、关键帧和损坏标志。返回数组与内部参考不共享可变内存。

编码／发送失败、参考丢失、序号错误或解码失败会关闭连接，使所有未完成调用失败，并沿用服务端失联停止流程。不回传旧图、不自动重试 step。CRC32 用于完整性检测，不是认证机制。

每连接一条有界回复队列，编码、打包和发送由同一线程按队列顺序完成。最多 8 条 pending RPC，读取线程最多 4 条。编码不占用请求接收或停止执行线程；stop 的实际执行可先于正在压缩的 observation 完成，其回复仍受本连接发送顺序及网络背压约束。心跳由 transport 管理；这些约束不提供硬实时期限，也不覆盖本体自身不返回的阻塞调用。服务端关闭等待回复线程完成编码器释放；原生编解码调用若不返回，关闭也没有硬性期限。

## 资源界限

每连接最多 32 个描述相机，RGB 单边最大 4096、单图最多 16 MiB，每份 observation 的 RGB 最多 32 MiB。XOR/zlib 的持久 RGB 参考最多 32 MiB，载荷不能超过声明像素字节；解压最多读取声明字节数加 1，并拒绝溢出、截断、拼接或尾随数据。H.264 载荷最多为声明 RGB 字节数加 64 KiB，解码器设置 `max_pixels`（宽按 64、高按 16 对齐，以容纳 FFmpeg 内部分配）及 `err_detect=explode`，随后核对实际显示尺寸。H.264 原生参考帧、转换和硬件缓冲另占内存，不受上述 32 MiB RGB 参考限制。普通 RPC 消息仍限制为 64 MiB。

这些是像素及载荷边界，不是进程 RSS 上限。打包、解码和有界排队可能保留额外副本；连接数和非 RGB 数据仍沿用既有服务限制。

## 离线基准

`lia-robots/scripts/benchmark_image_transport.py` 用独立进程回放同一组图像，比较 raw、XOR/zlib 和软件 H.264；`--h264-encoders x264 nvenc` 同时测试硬件编码。使用真实 RemoteEmbodiment、54D 动作和各相机来源时间，raw/zlib 逐像素检查，H.264 检查形状、类型及元数据，并记录 RGB PSNR、平均绝对误差、最大误差和逐帧 PSNR 分位数。`--save-samples` 保存首、中、末帧的源图与恢复图；画质计算与写图不计入 step/codec 时延。

报告包含服务端发出的完整 RPC 消息，以及实际序列化的 WebSocket 数据／控制帧字节（包括描述、reset、step、clock、stop、close），不含 HTTP upgrade、TCP/IP、TLS。按输入采样率换算 Mbps；回放本身不做控制周期等待。encode/decode 包含图像颜色转换、首次上下文创建及编解码，step 分位值包含请求、RPC 打包、网络与恢复，首次 reset 单独报告。CPU 分别记录服务端会话及客户端计时调用，RSS 包含预加载测试素材。

单个视频输入会复制为独立相机流；多路视频按最短帧数截取，不缩放。视频导入需要当前 Pixi default 中的 OpenCV；运行时压缩不需要 OpenCV。可用 `--arrays` 输入等长 RGB uint8 NHWC `.npy` 素材。报告会保存输入文件、视频 SHA256、尺寸、帧数、设备及参数。视频解码后的像素是无损比较的起点；已有视频压缩不代表原始传感器噪声。

合成样本、Isaac 录制与真实拍摄的通用运动素材应分别报告；本机 loopback 结果不能代替 robotd → GPU 现场链路、真机输入或任务成功率。没有统一的压缩比和时延达标线，应据实际工作负载选择 raw 或压缩模式。

## 实现职责与扩展

| 模块 | 职责 |
| --- | --- |
| `daemon/server.py`、`robots/remote/client.py` | 能力选择与确认、调用关联、回复顺序、失败关闭；传递完整已确认选项 |
| `rpc/image_codec.py` | Observation/StepResult 转换、每连接/相机上下文、代次与序号、尺寸变化/reset/缺失时释放、通用 RGB 和载荷预算 |
| `rpc/image_format.py` | 保持 wire 字段、公共 RGB 上限和 codec 接口；提供整数参数/能力校验的默认实现 |
| `rpc/image_codecs.py` | 显式 `CODECS` 映射、兼容参数入口；模式及后端 CLI 选项从映射派生 |
| `rpc/image_negotiation.py` | 组合允许列表、codec 能力及探测结果，验证选择与确认；不解释算法参数 |
| `rpc/xor_codec.py`、`rpc/h264_codec.py` | 参数与默认值、能力和探测、工厂、参考状态、关键帧、码流及校验语义 |

XOR 的上一帧字节只由 XOR encoder/decoder 持有；H.264 的原生上下文只由 H.264 encoder/decoder 持有。图像流只保存上下文对象、形状和序号，不保存算法的像素参考。`raw` 使用既有 ndarray wire 路径，不创建压缩图像流。

新编码方式实现 `ImageCodec` 并在 `CODECS` 增加一个实例：

- `name` 是双方约定的版本化 wire 名。`parameters` 的默认整数定义为 `{名称: (默认值, 最小值, 最大值)}`；`options()`、`validate_capability()`、`select()` 由 codec 负责，可在需要时覆盖默认校验。新算法用自己的默认值；`legacy_options` 只为已有快捷参数提供兼容映射。
- `backends` 声明可选发送端后端，第一项为默认后端；`capability(backend)` 选择本 codec 支持的偏好后端或自己的默认后端。选定值用于探测、确认和实际 encoder 创建，不把一个 codec 的后端强加给其他 codec。`constraints` 声明固定能力约束，`payload_overhead` 声明相对 RGB 字节数允许的载荷增量。
- `load()` 校验本地依赖；`probe(cameras, backend)` 检查编码可用性，返回能力补充字段，并在返回前释放临时资源。探测可以使用合成像素，不调用设备；可复用 `camera_shapes()` 检查相机和像素预算。
- `encoder(shape, options, backend)` 创建一个相机的 encoder。其 `encode(rgb, sequence)` 必须立即返回 `EncodedPayload(kind, checksum, payload)`，或抛出异常。
- `decoder(shape, options)` 创建一个相机的 decoder。其 `decode(EncodedImage)` 必须立即返回形状匹配的 RGB uint8，且返回数组不能污染内部参考。codec 验证 kind、独立起始帧、校验和、完整码流及有界解码。
- 两种上下文都提供幂等、不抛异常的 `close()`，调用完成时释放参考与原生资源；不靠 flush 等待未来 observation。工厂创建失败时由工厂释放已分配的部分资源，成功返回后由图像流管理生命周期。图像流在新 generation 时重建上下文，通用协议验证先于解码。

新增 codec 不需要修改 RPC 会话、图像流或其他算法。双方都要安装包含注册项的版本；注册表不动态导入远端提供的类型，不提供第三方插件自动发现。`test_image_codec_extension.py` 用仅在测试中注册的 codec 验证参数、独立默认值、能力、后端、多个连接、reset/尺寸/缺失、失败关闭和资源释放；正式支持范围仍为 raw、XOR/zlib 和 H.264。
