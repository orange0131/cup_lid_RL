# 启用 RPC 图像帧间传输

两端从相同的 li-agent revision 安装。下列命令从仓库根目录执行，使用根 Pixi 环境；不修改消费项目的 vendor 快照。完整参数与兼容行为见 [图像传输契约](../../lia-robots/docs/image-transport.md)。

```bash
pixi install --locked
pixi run --locked python -c 'from lia_robots.rpc.image_codec import H264; import av; print(H264, av.__version__)'
```

应输出 `h264-v1` 和 PyAV 版本。客户端需要 Python 和 `lia-robots[remote,h264]` 的依赖；消费项目使用自己的根 Pixi 清单锁定该包的源码 revision，不必引入 robotd 的 ROS 运行环境。

## 服务端

在 robotd 主机启动空 daemon，公布可供客户端选择的压缩能力（raw 始终保留）：

```bash
pixi run --locked robotd --endpoint ws://127.0.0.1:8765 daemon run \
  --image-transports xor-zlib-v1 h264-v1 --image-encoder x264
```

robotd 主机有兼容 NVIDIA 编码硬件及驱动时，将 `--image-encoder x264` 改为 `--image-encoder nvenc`；不会自动回退。首次能力查询会按声明相机尺寸用合成帧探测后端，不触发设备读取或动作；失败时不公布 H.264。初次观测和 reset 还需要初始化本连接的编码器，须单独评估时延。H.264 有损，RGB 相机宽高须为偶数。

供 GPU 主机访问时，将 loopback 改为 robotd 可达地址；使用现场已有 token/TLS 选项。daemon 默认 raw；开启后 raw 客户端仍可连接。已经运行的旧 daemon／worker 需要正常停止并以新版本重启。

在另一终端加载无设备 mock 验证协商：

```bash
pixi run --locked robotd --endpoint ws://127.0.0.1:8765 robot start \
  --config data/robotd.yaml --robots mock
```

mock 本身不提供相机，仅检验双端启用和调用。已有机器人实例沿用现场批准的配置和启动流程，压缩不改变设备参数。

## 客户端

```bash
pixi run --locked python - <<'PY'
from inspect_robots.scene import Scene
from lia_robots.robots.remote import connect, get_image_capabilities

capabilities = get_image_capabilities("ws://127.0.0.1:8765", robot_id="mock")
print(capabilities)

with connect(
    "ws://127.0.0.1:8765",
    robot_id="mock",
    image_transport="h264-v1",
    image_quality=23,
    image_keyframe_interval=60,
) as body:
    print(body.image_transport, body.image_encoder)
    observation = body.reset(Scene("hold", "Hold the pose"))
    print(observation.state_time, observation.state)
    body.stop()
PY
```

也可把客户端的质量和关键帧参数写为 `image_options={"quality": 23, "keyframe_interval": 60}`。该字典传给所选 codec，显式条目优先；现有快捷参数继续兼容。

同一个 daemon 可以同时接受不同编码连接。raw 客户端省略压缩参数即可；需要无损时客户端选择 `image_transport="xor-zlib-v1"` 和 `image_compression_level=1`，不必重启服务端。旧单值 `--image-transport` 仍兼容，但不能与 `--image-transports` 同时传入。

GPU 消费方将 endpoint、robot_id 换成已托管实例；EXPO-FT 仅在创建连接时透传上述参数，模型/reward/replay 接口不变。只运行上述 `get_image_capabilities()` 即可查询能力，不会自动 reset 或取得控制权。

关闭示例：

```bash
pixi run --locked robotd --endpoint ws://127.0.0.1:8765 robot stop mock
```

daemon 终端用 Ctrl-C 正常退出。

## 无硬件验证及基准

```bash
pixi run --locked robots-image-check
pixi run --locked python lia-robots/scripts/benchmark_image_transport.py \
  --frames 120 --cameras 3 --width 640 --height 480 --hz 20 \
  --output .lia/image-transport/synthetic
```

基准只启动本机独立回放进程。`report.json` 保存数据量、p50/p95/p99 时延、CPU、内存、raw/zlib 逐像素结果和 H.264 画质误差；生成的 `.npy` 可复用为后续比较输入。

已有三路录制视频时（替换为实际文件路径）：

```bash
pixi run --locked python lia-robots/scripts/benchmark_image_transport.py \
  --video /path/to/cam0.mp4 --video /path/to/cam1.mp4 --video /path/to/cam2.mp4 \
  --frames 120 --hz 20 --h264-encoders x264 nvenc --save-samples \
  --output .lia/image-transport/recorded
```

单个视频可只传一次 `--video`，此时复制为三路独立相机流，报告会注明该条件。帧间状态来自连续且变化的帧，不通过重复发送一张图衡量运动收益。

最后一条命令会使用本机 NVIDIA GPU，仅在有编码硬件时加入 `nvenc`；软件路径使用 `--h264-encoders x264`。硬件 codec 检查可显式运行 `LIA_TEST_NVENC=1 pixi run --locked robots-image-check`。
