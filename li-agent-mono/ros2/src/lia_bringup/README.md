# lia_bringup

按具体机器组合现有 ROS 驱动。机器入口决定使用哪些驱动和参数；本体类型定义装配与观测／动作接口，
不据此推断现场驱动。相同本体类型的另一台机器可以有自己的 launch，无需修改已有机器入口。

| 机器入口 | 机械臂 | 手部 | 相机 |
| --- | --- | --- | --- |
| `expo_ft.launch.py` | 双 FR3v2，172.16.0.3／172.16.0.2 | 双 O30i，默认只读、不写启动姿态 | 网口 435Le、左右腕 Gemini 305；保留原图像尺寸、帧率和 cam0 外参 |
| `fr3_mix.launch.py` | 双 FR3v2，复用 `lia_moveit` 的双 controller_manager 启动，关闭 move_group／RViz | 左 Sharpa、右 G20 | 两台 435Le，保留现有 primary／secondary_synced 配置 |
| `fr3_wuji.launch.py` | 双 FR3v2，同上 | 双 Wuji Hand 2 | 头部 435Le、左右腕 Gemini 305，各自 standalone |

mix 与 Wuji 入口在准备动作中调用相应本体的 `config()` 读取实例 YAML，不构造本体或申请控制权。
`robot_config` 默认是仓库根目录下的 `data/robots/franka_lsharpa_rg20.real.yaml` 或
`data/robots/franka_wuji.real.yaml`，可传绝对路径。设备身份统一从 `device_ids` 读取；
本体与驱动应使用同一份实例配置。Wuji 的机械臂地址和手序列号仍由该文件中的环境变量提供。

`fr3_wuji` 的相机角色为 `cam0=head`、`cam1=左腕`、`cam2=右腕`。头部以 10 fps 发布 1280×800 RGB（MJPG）与对齐深度（Y16），
使用 AMR Perception preset；两个腕部发布 640×480 RGB，由 SDK 选择匹配的帧率及格式。相机名称保持现有 `/camN/...` 接口；
头部深度以 `16UC1` 毫米数据进入本体 `sensors.head_depth`。相机可独立更新，不要求三路硬件同步。
三路分别在 0／6／9 秒启动，以降低 Orbbec 全局设备锁的初始化竞争；这是错峰启动，
不代表等待设备就绪。驱动发布和实际帧更新仍须单独检查。

工位通过 `machine.py` 的 `supervise` 统一监听所属 launch 的进程退出。
工位显式声明 `controller_manager/spawner` 是允许成功完成的初始化任务；
它失败或其余进程退出时发出 Shutdown，关闭整组进程；同一次故障只发出一次关闭请求。
识别使用 ROS Node 的包名与 executable，不检查命令行中是否出现 `spawner` 字样。
每次 ROS launch 调用只运行一个工位，关闭覆盖该调用中的进程，不影响其他调用或外部已启动的驱动。
此机制负责进程清理，设备停止仍依赖驱动退出处理及设备侧保护。

`config/wuji_head_camera.yaml` 与 `wuji_wrist_camera.yaml` 保存 Wuji 相机的驱动调参；
设备身份与图像尺寸仍只从本体实例读取。mix 保留 `camera_params.yaml` 与 `camera_secondary_params.yaml`，
两种工位各自维护相机启动时序。

`machine.py` 还提供作用域隔离的原生 launch include。工位文件直接组合现有驱动入口；
感知模型、场景标定和任务规划服务由调用方另行组合。启动与关闭命令见仓库机器人 quickstart。

`hands.launch.py`、`dual_435le.launch.py` 是 mix 的子入口。robotd 的 `real_fr3_mix`／`real_fr3_wuji`
连接外部启动的驱动，真机实例未绑定自动启动命令。

`expo_ft.launch.py` 从 `config/expo_ft.yaml` 读取该工位的机械臂地址、安装外参、CANFD 设备索引、相机身份和 cam0 TF；通过 `station_config` 切换配置。`active_arms` 默认为 `left`，只启动左臂硬件、状态广播器和轨迹控制器，关节状态源也只包含左臂；不连接或等待右臂。设为 `both` 可启动双臂，`right` 可只启动右臂。相机在 0／6／12 秒启动。`start_hands` 默认 false，不启动、连接或等待双 O30i；显式设为 true 时启用双手，`hands_read_only` 默认 true。`start_arms`、`start_cameras` 可分别关闭组件，`start_arm_controllers` 决定是否激活轨迹控制器。模型服务仍独立运行；单左臂模型继续只输出七维机械臂动作。

该入口不启动 move_group；MoveIt 软件已安装，但规划服务、手模型和完整工位碰撞模型需按对应场景单独组合。硬件驱动应只由一个工位入口持有。

EXPO 相机进程自动加载安装到本包 `config/fastdds_camera.xml` 的 Fast DDS profile，源文件为 `ros2/fastdds_camera.xml`；每个 DDS participant 的共享内存段为 128 MiB。该设置仅作用于相机启动作用域，不改变宿主 `/dev/shm` 容量或 Orbbec 设备锁权限。
