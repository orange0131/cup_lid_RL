# 通过 MCP 控制机器人

将机器人接入 MCP 后，客户端可以发现工具、准备控制会话、读取相机和状态、规划并执行运动，最后停止并释放控制权。
真机、Isaac 和 mock 使用同一套调用流程；切换时修改机器人实例、连接地址和对应设备的运动参数。

## 复制与配置

所有命令从仓库根目录运行。将整个 quickstart 目录复制到 `.lia`，配置和客户端都直接使用复制后的文件：

```bash
mkdir -p .lia
cp -r docs/quickstart/robot-mcp .lia/
pixi run --locked -e mcp python .lia/robot-mcp/configure.py
```

已有 `.lia/robot-mcp` 时保留其中的配置和记录，只更新需要的模板文件，不重复覆盖整个目录。
`configure.py` 只把 `agent.json` 中的 `@REPO_ROOT@` endpoint 模板替换为当前仓库绝对路径，
继续使用默认的 `.lia/run/robotd.sock`；已填写的 endpoint 不会被修改。

| 文件 | 用途 |
| --- | --- |
| [agent.json](agent.json) | Isaac `isaac_fr3_mix` 的 MCP 配置；两种启动方式共用 |
| [client.py](client.py) | 通用客户端：发现、prepare、观测、可选运动、stop 和 close |
| [target.json](target.json) | 双 FR3v2 左臂七轴目标模板，按当前观测填写数值 |
| [agent.mock.json](agent.mock.json)、[target.mock.json](target.mock.json) | 无硬件示例配置与目标 |
| [configure.py](configure.py) | 复制后填入本机 socket 绝对路径，不启动服务或机器人 |
| [agnes-observer.json](agnes-observer.json) | 可选的 Agnes 公开进度观察器配置 |

默认使用 `isaac_fr3_mix`，先准备好 [Isaac 环境](../robots.md#isaac-双-fr3v2)，robotd 的 launch 会启动模拟器。
启动服务的各终端都要使用一致的 `ROS_DOMAIN_ID` 与网络设置；连接跨主机驱动时按工位要求配置 `ROS_LOCALHOST_ONLY`。

| 环境 | `agent.json` 的 `robots` 键 | Pixi 服务环境 | 启动前准备 |
| --- | --- | --- | --- |
| Isaac（默认） | `isaac_fr3_mix` | `mcp-ros` | Isaac 环境就绪 |
| 真机 | `real_fr3_mix`、`real_fr3_wuji` | `mcp-ros` | 按[真机准备](../robots.md#真机准备)配置工位、驱动和标定 |
| 无硬件 | `mock` | `mcp` | 使用本页[可选 mock 示例](#无硬件试用可选) |

`robots` 是 MCP 可访问的实例清单，名称必须与 `robotd robot list` 中运行的实例一致。
切换实例时修改 `.lia/robot-mcp/agent.json` 的键，并将下面启动命令中的实例名一起修改；服务重启后配置才生效。
真机 YAML 保存既有工位配置，使用前应换成你的工位参数。使用独立清单时，同时修改 `robotd_config` 和分开启动的 `--config`。

`robotd_config` 仅在 `workbench up` 组合启动时必需，用于加载实例及启动依赖；
`workbench mcp` 只连接 `endpoint` 指定的已有 daemon，可以省略此字段。模板保留它，便于两种方式共用配置。
`../../data/robotd.yaml` 相对于 `.lia/robot-mcp/agent.json` 解析，`root: "records"` 同样相对于配置文件目录。
连接已有 daemon 时，将 endpoint 改成它的实际地址；JSON 不会展开 `$PWD` 或环境变量。

模板运动参数以 rad 为单位；按实际设备调整速度、加速度和容差。含 G20 等 count 坐标的装配应通过
`joint_tolerances` 配置对应 count 容差，保留其他关节的 rad 容差。单位和关节名称由 `robot_describe` 返回，
完整参数见 [MCP 配置与控制契约](../../../lia-workbench/README.md#独立机器人-mcp)。
`backend: "pyroki"` 启用 FK、IK 和规划，当前后端不检查碰撞；只需要观测和有限关节运动时可设为 `null`。

## 启动服务

选择下面一种方式。各终端都从仓库根目录运行，以下命令与默认 Isaac 模板一致。

### 分开启动 robotd、机器人实例与 MCP

按终端 A → B → C 的顺序启动。新终端不会继承其他终端的 `export`。

**终端 A：启动 robotd，保持前台运行。** 已有 daemon 时跳过此步，后续使用它的实际 endpoint。

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e mcp-ros robotd \
  --endpoint "unix://$PWD/.lia/run/robotd.sock" daemon run
```

看到 `robotd ready at ...` 后继续。此时只启动 daemon，还没有加载机器人实例。

**终端 B：启动选定实例并检查状态。** 实例已经运行时，只执行状态查询。

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e mcp-ros robotd \
  --endpoint "unix://$PWD/.lia/run/robotd.sock" robot start \
  --config data/robotd.yaml --robots isaac_fr3_mix
```

检查状态：

```bash
pixi run --locked -e mcp-ros robotd \
  --endpoint "unix://$PWD/.lia/run/robotd.sock" robot status isaac_fr3_mix
```

等待启动命令成功、状态显示 `running` 后继续。robotd 管理该实例的 worker 和引用的 launch；
Isaac 实例会启动模拟器，真机实例仍依赖就绪的工位驱动。命令返回后，终端 B 可继续运行客户端。

**终端 C：启动 MCP，保持前台运行。** 它读取 `agent.json` 中的 endpoint，连接终端 A 的 daemon。

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e mcp-ros workbench mcp --config .lia/robot-mcp/agent.json
```

输出包含 `mcp: http://127.0.0.1:8090/mcp` 和 `daemon_owned: false`。
MCP 退出后，已有 daemon、实例和外部驱动继续运行。

### 组合启动环境

需要本次服务管理 robotd 时，显式使用 `up`，保持前台运行：

```bash
export LIA_HOME="$PWD/.lia"
pixi run --locked -e mcp-ros workbench up --config .lia/robot-mcp/agent.json
```

沿用同一配置的 endpoint，无需修改地址。endpoint 已被占用或 socket 文件残留时，启动报错；
不会接管已有 daemon、自动删除 socket 或换地址。需要连接已有 daemon 时使用 `workbench mcp`。

输出包含 `daemon_owned: true`。此模式只启动 `agent.json` 列出的实例及其在 robotd 清单中引用的 launch。
Isaac 实例已配置模拟器 launch；真机实例当前未绑定驱动 launch，需使用已就绪的工位驱动，或按
[启动命令契约](../../../lia-robots/README.md#注册运行依赖的启动命令)将工位脚本交给 robotd 管理。

两种模式都在客户端显式调用 `control_prepare` 时取得控制权并执行本体 reset。
reset 可能连接设备、保持姿态或重置仿真场景，具体行为见 `robot_describe` 的 `preparation_effects`。

## 发现工具并读取观测

复制的 `client.py` 从同目录的 `agent.json` 读取实例名和 MCP 地址，准备会话并读取观测；
设置 `LIA_MCP_TARGET` 后才提交目标。另一个终端运行：

```bash
unset LIA_MCP_TARGET
pixi run --locked -e mcp python .lia/robot-mcp/client.py
```

应看到工具列表、实例描述、关节位置、相机元数据，以及最后的停止和关闭结果。
图像由 MCP `ImageContent` 返回，支持图像的客户端可以直接显示；终端示例只打印结构化状态。
`operation_status` 不续期，客户端等待期间通过 `control_renew` 续期。
模板只配置一个实例；增加多个实例时，客户端默认选择配置中的第一个。

## 执行关节运动

编辑复制后的 `.lia/robot-mcp/target.json`：`group` 取自 `robot_describe.groups`，
`targets` 完整列出该组所有关节及其设备单位值。模板包含 `left_arm` 的七个关节，单位为 rad。
将全部 `null` 替换为最近一次 `robot_observe.positions` 中的对应数值，再在允许范围内小幅修改一个关节，
例如第一轴观测值加 `0.03` rad。客户端会在连接服务前拒绝尚未填完的目标。

目标是绝对位置，不是相对位移；其他组保持测量起点。检查目标、单位、运动范围和配置限值后运行：

```bash
LIA_MCP_TARGET=.lia/robot-mcp/target.json \
  pixi run --locked -e mcp python .lia/robot-mcp/client.py
```

每次客户端运行都会 prepare；若 reset 改变场景，必须据此核对目标与执行起点。
`request_key` 标识一次逻辑请求，重试保留原 key 和参数，新动作使用新 key。
准备和运动返回 operation ID，分别检查 `feedback_reached` 与 `stop_confirmed`；任务成功由调用方判断。

`robot_move_joints` 使用直接关节轨迹，不经过 PyRoki。需要规划时，将客户端中的该调用替换为以下两步，放在同一控制会话内：

```python
plan = await call('robot_plan', session_id=sid,
                  group=target['group'], targets=target['targets'])
print(plan)
result = await wait_operation(await call(
    'robot_execute_plan', session_id=sid, request_key=uuid.uuid4().hex,
    plan_id=plan['plan_id']))
```

`robot_fk` 和 `robot_ik` 使用描述中支持计算的模型链。计划过期、模型变化或起点不匹配时，重新观测并规划。
运动速度、加速度由配置限制；轨迹按机器人时钟执行，`operation_timeout_s` 按墙钟计时。
仿真慢于实时或目标距离大时，应先检查计划时长与起点，再配置期限；客户端轮询期限不会延长服务端运动期限。

## 无硬件试用（可选）

复制目录后，用 mock 配置替换工作副本中的 `agent.json` 并初始化路径，再组合启动：

```bash
cp .lia/robot-mcp/agent.mock.json .lia/robot-mcp/agent.json
pixi run --locked -e mcp python .lia/robot-mcp/configure.py
export LIA_HOME="$PWD/.lia"
pixi run --locked -e mcp workbench up --config .lia/robot-mcp/agent.json
```

MCP 只选择 `mock`，不会启动清单中的其他实例。另一个终端执行两关节 arm 的示例目标：

```bash
LIA_MCP_TARGET=.lia/robot-mcp/target.mock.json \
  pixi run --locked -e mcp python .lia/robot-mcp/client.py
```

若采用分开启动，将 A、B、C 命令中的环境改成 `mcp`、实例名改成 `mock`。
切回 Isaac 时从源码目录重新复制 `agent.json`，执行 `configure.py`；真机再改实例与工位配置。
切换前先结束旧控制会话和服务，再启动新配置。

## 查看监控页面（可选）

前端使用根 `recording` 环境构建。关闭 MCP 服务后，将构建目录加入配置：

```bash
pixi run --locked -e recording workbench-web-build
pixi run --locked -e mcp python - <<'PY'
import json
from pathlib import Path

path = Path('.lia/robot-mcp/agent.json')
config = json.loads(path.read_text())
config['web_dir'] = str(Path('lia-hub/web/dist').resolve())
path.write_text(json.dumps(config, indent=2) + '\n')
PY
```

按之前选择的 `workbench mcp` 或 `workbench up` 命令重启服务。
打开 `http://127.0.0.1:8090/`，运行客户端后查看调用、会话、反馈和缓存相机观测。
页面显示缓存观测的来源时间；需要更新时，由客户端再次调用 `robot_observe`。

会话结束后，从记录入口下载完整 RRD，或打开独立的 Rerun 页面回看。
页面关闭或刷新不改变控制会话的租期。外部 agent 进度需要下面的观察适配器接入。

## 接入 Agnes（可选）

在 Agnes 中添加一个标准 Streamable HTTP MCP server，地址为 `http://127.0.0.1:8090/mcp`。
准备好 Agnes 服务地址、会话 ID、认证凭据与可用的 provider／model，然后在该会话中调用机器人工具。
通过实际工具调用检查图像、状态和运动反馈；SDK probe 只检查 SDK 是否可用。
远程部署还须满足 [MCP 身份与监控契约](../../../lia-workbench/README.md#agent-监控与通用事件)：TLS 认证代理验证用户后注入其专属 principal token，
不能向浏览器分发后端 Bearer，也不能用公开静态共享 token 代替用户认证。

要在 Lia 页面同时查看 Agnes 的公开进度，启动下面的只读观察器。它订阅已有会话，控制会话的续期仍由 MCP 客户端负责。
安装固定 revision 的官方 SDK workspace：

```bash
git clone https://github.com/AgnesAI-Labs/agnes-harness.git .lia/agnes-upstream
git -C .lia/agnes-upstream checkout 98bc11572ba162bcdf6ce2b29612a44508faf951
pixi run --locked -e agnes agnes-sdk-install .lia/agnes-upstream
```

`agnes-sdk-install` 的 upstream 参数默认也是 `.lia/agnes-upstream`。保留上游已跟踪源码不变，
适配器会校验 revision。

复制目录已包含 [agnes-observer.json](agnes-observer.json)。按 [观察适配器配置](../../../lia-workbench/integrations/agnes/README.md#配置与入口)
修改 `.lia/robot-mcp/agnes-observer.json` 中的 socket 路径和 `USER_SELECTED_SESSION`。
上游目录与凭据路径相对于观察器配置文件解析。

观察器要求监控 Bearer 文件。先生成 `.lia/robot-mcp/monitor-token`（不要覆盖正在使用的凭据）：

```bash
pixi run --locked -e mcp python - <<'PY'
import os
import secrets

fd = os.open('.lia/robot-mcp/monitor-token', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as stream:
    stream.write(secrets.token_urlsafe(32) + '\n')
PY
```

在 `agent.json` 合并以下身份与白名单，再重启 MCP：

```json
{
  "token_files": {"lab-user": "monitor-token"},
  "source_scopes": {
    "lab-user": [{
      "source": "agnes",
      "source_instance_id": "lab-agent",
      "source_session_id": "USER_SELECTED_SESSION"
    }]
  }
}
```

这段只合并 `token_files` 与 `source_scopes`，保留原配置；session 必须与观察器配置完全一致。
启用后原先无认证的 Python client 与浏览器直连会被拒绝；控制客户端须从文件读取 Bearer 并通过 HTTP Authorization 提交，
浏览器须经过认证代理。MCP 控制客户端与该用户的浏览器代理都映射 `lab-user` 才能查看同一调用链；先前 `local` 主体记录不会改归属。
Bearer 文件权限为 `0600`，不把 token 放入 JSON 正文或浏览器。
Agnes 端 JWT／source-auth／portal-identity 按适配器文档引用凭据文件；非 loopback monitor 用 HTTPS、Agnes WebSocket 用 WSS。

```bash
pixi run --locked -e agnes node lia-workbench/integrations/agnes/cli.mjs .lia/robot-mcp/agnes-observer.json
```

观察器收到的 `persisted:false` 回执表示服务已接纳事件；完整记录在对应 Run 结束后可用。
在监控页面检查来源、公开进度和调用关联。Agnes 服务与 provider 的启动方式使用你的部署配置。

## 关闭

先结束客户端控制流程，核对 stop／close 结果，再对观察器和 MCP 服务按 Ctrl-C。
组合模式清理本次 daemon、worker 和依赖。分开启动时，终端 C 的 MCP 退出后 daemon 与实例仍在运行；
在终端 B 停止本次实例：

```bash
pixi run --locked -e mcp-ros robotd \
  --endpoint "unix://$PWD/.lia/run/robotd.sock" robot stop isaac_fr3_mix
```

mock 使用 `-e mcp` 与 `robot stop mock`；其他实例和 endpoint 与启动时保持一致。
最后在终端 A 按 Ctrl-C 关闭本次启动的 daemon；连接他人已有环境时保留其 daemon。
停止未确认、清理错误或进程被强杀时先检查实际设备和记录，不从退出码或页面消失推断已停止。
记录保留在 `.lia/robot-mcp/records`，服务重启不恢复控制权或重放旧操作。
