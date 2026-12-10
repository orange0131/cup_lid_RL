# robotd CLI 使用方式

robotd 托管机器人实例，管理实例生命周期和客户端控制会话。CLI 用于启动、停止和查看这些实例，以及查询连接、控制权和运行日志。

本文命令由 `lia_robots.daemon` 实现，安装 `lia-robots[remote]` 后提供 `robotd` 入口；也可运行 `python -m lia_robots.daemon`。

## 命令概览

命令统一采用 `robotd <对象> <动作>`：`daemon` 表示服务，`robot` 表示机器人实例，`client` 表示客户端会话，`route` 表示客户端与机器人的当前控制关系。`list` 列表、`status` 详情、`logs` 日志在各对象下保持相同含义。前台运行服务使用 `run`；向服务请求启动实例使用 `start`。

```text
用法：
  robotd [OPTIONS] <OBJECT> <COMMAND> [ARGS]

命令：
  daemon run [-c <CONFIG>]       在前台运行服务，可同时加载实例
  daemon status                 查看服务状态
  daemon logs                   查看服务日志

  robot list                    列出机器人实例及其控制者
  robot start -c <CONFIG>        启动配置中的机器人实例
  robot stop <ROBOT_ID>          停止指定机器人实例
  robot status <ROBOT_ID>        查看指定实例的详细状态
  robot logs <ROBOT_ID>          查看指定实例的日志

  client list                   列出已连接的客户端会话
  route list                    查看哪个客户端正在使用哪个机器人

全局选项：
  -e, --endpoint <URI>           robotd 服务端点
      --token-file <PATH>        连接服务使用的认证令牌文件
      --timeout <SECONDS>        管理请求等待时间；默认 60 秒，start 按配置延长
  -o, --output <FORMAT>          查询输出格式：table（默认）或 json
      --no-trunc                表格输出不截断字段
  -v, --verbose                 输出 CLI 诊断信息
  -h, --help                    查看帮助
  -V, --version                 查看版本
```

全局连接和输出选项放在对象之前；命令专用选项放在动作之后。各层级都支持 `--help`。`--output` 用于 `list` 和 `status` 查询；`--no-trunc` 仅作用于表格。诊断与错误写入 stderr，查询结果写入 stdout。

运行目录由 `LIA_HOME` 指定，未设置或为空时使用 `~/.lia`。支持 `~` 和相对路径，相对路径按启动进程的工作目录解析。
默认端点为 `unix://<LIA_HOME>/run/robotd.sock`；显式 `--endpoint` 优先，支持 `unix://`、`ws://` 和 `wss://`。

```bash
export LIA_HOME="$HOME/.lia"
robotd daemon run
# 另一个终端使用相同的 LIA_HOME
robotd daemon status
```

| 内容 | 位置 |
| --- | --- |
| 默认公共 Unix socket | `$LIA_HOME/run/robotd.sock` |
| 每次 daemon 的 worker socket 与运行日志 | `$LIA_HOME/run/d-<随机目录>/` |
| 按设备身份划分的锁文件 | `$LIA_HOME/locks/<身份哈希>.lock` |

进程内本体与 daemon worker 共用设备锁目录；操作同一设备的进程须使用相同的 `LIA_HOME`。
锁由内核 `flock` 持有，进程退出即释放；锁文件保留，不能通过删除锁文件来解锁。
daemon 正常退出会清理自己的运行子目录，不删除共用锁文件。`--endpoint` 仅覆盖公共监听地址，不改变锁和 worker 目录。

`LIA_HOME` 管理运行状态，不决定程序安装位置。`robotd` 是 `lia-robots/pyproject.toml` 中声明的 Python console script，
由 Pixi 安装到 `.pixi/envs/default/bin/robotd`。先执行 `pixi install --locked`，
再用 `pixi run --locked robotd ...`；进入 `pixi shell` 后可直接使用下文的 `robotd` 命令。

CLI 中的 `ROBOT_ID` 是 `robotd.yaml` 的托管名称；客户端连接参数 `robot_id`、查询结果中的 `robot_id` 和 route 也使用它。它不要求与本体 YAML 的 `robot_id` 相同。所有查询和实例操作只作用于所选端点的 robotd。

## 服务与实例生命周期

`robotd daemon run` 运行服务进程，`robotd robot start/stop` 管理服务内的实例。实例命令连接已有服务，完成请求后退出；启动或停止一个实例不改变其他实例的生命周期。

### 选择实例

仓库统一使用 [`data/robotd.yaml`](../../data/robotd.yaml)，覆盖当前支持的四种本体，不按 mock、仿真或真机拆分托管配置。命令从仓库根目录运行，并用 `--robots` 选择本次需要的实例。

| 托管名称 | 本体类型 | 运行条件 |
| --- | --- | --- |
| `mock` | `lia_mock` | 无设备依赖 |
| `isaac_fr3_mix` | `franka_lsharpa_rg20` | 左 Sharpa／右 G20 的 Isaac 场景 |
| `isaac_fr3_sharpa` | `franka_sharpa` | 双 Sharpa 的 Isaac 场景 |
| `isaac_fr3_wuji` | `franka_wuji` | 双 Wuji 的 Isaac 场景 |
| `real_fr3_mix` | `franka_lsharpa_rg20` | 与现场设备匹配的真机配置 |
| `real_fr3_wuji` | `franka_wuji` | 机械臂地址与手部序列号环境变量；三路相机身份和尺寸已写入实例配置 |

三个 Isaac 实例注册了 GUI 场景启动命令并启用场景 reset，共用默认 ROS 端点，同一 ROS domain 按需选择一个装配。
真机实例需先完成设备、驱动和标定准备；未选中的实例文件和启动命令不会解析，
因此启动 mock 或仿真不要求填写真机环境变量。`data/robots/*.example.yaml` 用于编写实例配置，不列入启动清单。

### 运行服务

```bash
robotd daemon run
robotd --endpoint ws://127.0.0.1:8765 daemon run
robotd daemon run --config data/robotd.yaml --robots mock
```

`daemon run` 在前台运行；不传配置时启动空服务，传入 `--config` / `-c` 时同时启动配置中的实例，可用 `--robots <ID,...>` 限定启动范围。目标端点已被服务占用时报错。SIGINT / SIGTERM 触发会话清理和所有实例的关闭；后台运行由进程管理器负责。

`daemon run --image-transports xor-zlib-v1 h264-v1 --image-encoder x264` 提供客户端可选择的 RGB 帧间传输能力；编码后端可选 `nvenc`，要求 robotd 主机有兼容 NVIDIA 编码硬件和驱动。默认仅 raw；允许列表始终保留 raw，参数传给此 daemon 的所有 worker。H.264 经声明相机尺寸探测后才公布。旧单值 `--image-transport` 保持兼容，与多值参数互斥。

网络监听的认证令牌由全局 `--token-file` 指定；TLS 证书和私钥使用 `daemon run --cert <PATH> --key <PATH>`，两者必须同时提供，并配合 `wss://` 端点。

### 启动实例

```bash
robotd robot start --config data/robotd.yaml --robots mock
robotd robot start -c data/robotd.yaml --robots isaac_fr3_wuji
```

`robot start` 向已运行的 robotd 请求启动实例，完成后退出。服务未运行时报错。不传 `--robots` 会尝试启动配置中所有实例；统一清单包含不同运行条件，应显式选择。`--robots` 限定要启动的实例 ID，未知或重复 ID 报错。

配置沿用 [robotd 配置格式](../README.md#进程内与-robotd-托管)。`--config` 指向 CLI 所在机器的文件，引用路径相对该文件解析；远程启动需把解析后的配置传给服务，设备地址与运行依赖属于服务所在环境。

这里解析的是 robotd 配置及其引用的本体实例 YAML；`calibration_file` 等本体运行资源仍由服务所在机器提供，不上传资源文件。运行资源的绝对路径指向服务机器，原有相对路径按服务工作目录解释。

同一服务内实例 ID 唯一。重复启动正在运行的实例报错，不隐式替换配置或重启。停止后的实例可用同一 ID 再次启动。批量启动前校验全部配置；若启动过程中失败，清理本次已启动的实例并报告失败，不影响此前运行的实例。

启动成功表示实例 worker 已就绪；设备是否已连接、控制权是否已取得，仍由本体和会话契约决定。

配置了 `launch` 时，先执行注册命令并通过可选就绪检查，再启动本体；
`robot start` 按配置延长等待时间。启动机制不区分 Isaac、ROS 或其他应用，配置与生命周期契约见
[注册启动命令](../README.md#注册运行依赖的启动命令)。超长停止流程可显式设置
`robotd --timeout 180 robot stop <ID>`；请求超时不代表服务端操作已经取消，应查询实例状态。

### 停止实例

```bash
robotd robot stop isaac_fr3_wuji
```

`robot stop` 撤销目标实例的控制会话，停止设备动作并关闭该实例的 worker；robotd 服务及其他实例继续运行。只有清理完成才报告成功；停止失败或无法确认时返回错误。重复停止已停止的实例成功返回，未知 ID 报错。
配置了 `launch` 的实例还会关闭自己启动的命令进程组，顺序为先本体、后运行依赖。

`robot stop` 是实例生命周期操作；客户端仅需停止运动并保留实例时，使用本体的 `stop()`。

## 查询

```bash
robotd daemon status
robotd robot list
robotd robot status isaac_fr3_wuji
robotd client list
robotd client list --robot isaac_fr3_wuji
robotd route list
robotd route list --robot isaac_fr3_wuji
robotd --output json robot list
```

| 命令 | 展示内容 |
| --- | --- |
| `daemon status` | 服务端点、服务运行状态，以及实例和连接数量 |
| `robot list` | 实例 ID、类型、worker 状态、设备连接状态和当前控制会话 ID |
| `robot status <ROBOT_ID>` | 单个实例的详细状态，包括当前控制会话 ID、worker PID、退出码及可用的故障信息 |
| `client list` | 会话 ID、连接来源、目标实例 ID、是否持有控制权 |
| `route list` | 当前持有控制权的客户端会话与机器人实例的对应关系 |

`robot list` 展示服务本次运行期间托管过的实例，包括已停止和失败的实例，便于定位故障。worker 状态与设备连接状态分别展示；无法取得的状态显示为 `unknown`，不根据进程存活推断设备在线。

`client list` 按会话展示：一个调用程序可以建立多个会话，连接存在不代表持有控制权。

空列表是成功结果；无法连接服务或查询未知实例返回错误。JSON 输出保留完整字段，使用 JSON `null` 表示没有控制会话。

### 查看使用关系

`route list` 专门回答“哪个 client 正在使用哪个 robot”。每行是一条当前控制关系，包含客户端会话 ID 和机器人实例 ID；`--robot <ROBOT_ID>` 可筛选指定机器人。例如：

```text
CLIENT_SESSION    ROBOT_ID
session_a         isaac_fr3_wuji
session_b         isaac_fr3_sharpa
```

这里“正在使用”表示持有控制权，不要求机器人此刻正在运动。只读连接和尚未取得控制权的会话出现在 `client list` 中，不出现在 `route list` 中。每个机器人最多对应一个控制会话；释放控制权后，对应关系消失。无人持有控制权时返回空列表；空闲机器人的状态仍可通过 `robot list` 查看。

`route list` 是只读查询，不改变控制权，也不调用本体用于原生命令流转发的 `route(source)`。

## 日志与帮助

```bash
robotd daemon logs
robotd robot logs isaac_fr3_wuji --tail 100
robotd robot logs isaac_fr3_wuji --follow
robotd --help
robotd robot --help
robotd robot start --help
```

两类 `logs` 命令默认返回最近 100 条运行日志后退出；`--tail <N>` 指定条数，`--follow` / `-f` 持续跟随，Ctrl-C 只结束日志查看。`daemon logs` 查看服务日志，`robot logs` 必须指定实例 ID。日志不包含认证令牌；机器人观测、实验数据和测评记录不属于此命令。

运行日志保留到该 daemon 退出，正常停止的实例仍可查日志；同一实例重新启动后继续追加。日志跟随只输出已经写完的行。

退出码约定：`0` 表示命令成功，`1` 表示连接或操作失败，`2` 表示命令行用法错误。查询成功不等于设备健康，设备状态由结果字段表达。
