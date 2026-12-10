# RoboDojo 接入契约

RoboDojo 适配器让 Inspect 调度 Policy、Controller 和 Approver，同时保留官方环境的机器人、任务、仿真、支持机器人及评分。下文说明保留源码中的原生任务语义；当前运行入口依赖的旧记录与传输接口尚未迁移，不宣称已经完成新运行时接入。

实现位于 [`lia_robodojo`](../lia_robodojo/)。

## 调度与进程边界

```mermaid
flowchart LR
  P[外部 Inspect Policy] --> C[Inspect Controller]
  C --> A[NativeBoundsApprover]
  A --> E[RoboDojoEmbodiment]
  E --> W[独立官方 Python worker]
  W --> N[官方 take_action 与任务/支持机器人]
  N --> O[原生 RGB、state、reward、done]
  O --> E
  E --> R[Observation / StepResult / TrialRecord]
  R --> S[纯 scorer 与严格产物核对]
```

Inspect 是唯一的 policy/chunk 调度器。worker 不连接模型服务器，也不运行官方 policy deploy loop；一次 `step()` 完成一次原生 `take_action()`。两臂在官方同一控制序列中提交、插值和执行。连接、IPC 和执行响应使用 wall-clock 截止时间；动作执行及观测时间使用官方仿真时钟。

worker 使用专属本地 socket 与子进程组。协议包含版本、请求序号、episode ID 和 action 序号；JSON 元数据与 ndarray 二进制分别传输，不使用 pickle。重复或乱序动作、terminal 后 step、未结束回合的 reset 均拒绝。超时、断线或可能已经执行动作的错误会关闭整个会话，不重发动作。关闭会话会回收 worker 及其 monitor 子进程。

worker 先发送 `close` acknowledgement，再关闭环境、monitor 与 Kit；Isaac 的默认 shutdown 会直接结束 Python，不能把回复放在它之后。client 收到 acknowledgement 后仍等待实际进程退出，verifier 要求完成 worker 的 exit code 为 0。startup 或 cleanup 错误须保留非零退出，不能被 Kit 的默认成功退出覆盖。runtime metadata 分别记录安装的包版本、Kit 实际加载的模块版本、runtime profile、源码兼容 patch 和依赖 lock / SDK 审计。每个 reset / action observation 的 RGB bytes 在 worker 侧计算 SHA256，Embodiment 校验后才交给 Policy；新进程的 RTX 渲染比较另使用实测误差范围。

`info` 在连接前可读取。`reset` 选择 Scene metadata 中的 saved-layout ID；`close` 中止未完成回合并清理资源。这里只承诺本地 single-environment worker；容器探测脚本不等于跨主机 RPC 部署。

## RoboDojo 动作与观测

官方 `arx_x5` 选择两台 ARX X5。部分竞争任务另有支持 Franka，但 policy 仍只控制两台 X5。joint action 为绝对目标，顺序如下：

| 区间 | 内容 | 单位与边界 |
| --- | --- | --- |
| `a[0:6]` | 左臂关节目标 | rad，官方 X5 URDF / USD 边界 |
| `a[6:7]` | 左 gripper | 原生 `[0,1]`，保留官方 polarity |
| `a[7:13]` | 右臂关节目标 | rad，官方 X5 URDF / USD 边界 |
| `a[13:14]` | 右 gripper | 原生 `[0,1]`，保留官方 polarity |

`NativeBoundsApprover`、Embodiment 和 worker 使用同一校验：14D、数值有限、官方边界。非法动作被拒绝，合法动作不修改。官方资产同时定义控制器、关节顺序和 gripper 映射；worker 在 reset 后比对 articulation 与 URDF 限位。默认配置为 25 Hz、`dt=0.004`，一次普通动作执行 10 个 physics steps，前 80% 插值、后 20% hold。支持机器人的原生处理可能增加物理步进；保留原生处理并记录实际步数。

Inspect 0.59.0 的 `DeltaLimitApprover` 对绝对 joint target 可以按上一批准动作限制变化；首个动作没有这个参考。默认阈值来自 action range 的 5%，因此 rad 与 normalized gripper 使用不同阈值。它会改变官方动作，headless 评估使用严格拒绝的 `NativeBoundsApprover`。这不提供真实硬件安全保证，也不代替官方控制器。

native EE 为两臂各 `[x,y,z,qw,qx,qy,qz] + gripper`，总共 16D，pose 是绝对目标。当前明确拒绝 EE：Inspect 默认 limiter 拒绝绝对 quaternion 的逐分量限制；delta quaternion 的零点也不是全零。未来支持需要定义 pose frame、单位 quaternion、`q/-q` 等价、角距离限制和执行参考，再验证 native IK 与评分，不能把它解释成 delta action。

Policy 只看到 `cam_head`、`cam_left_wrist`、`cam_right_wrist` RGB、native instruction、两臂 joint/gripper/EE pose，以及供绝对 joint action 参考的 `joint_target_state`。图像为 RGB uint8 HWC；`state_sources` 区分 measured arm state、native EE pose、初始 gripper 归一化测量，以及之后由上次 native control 推导的 gripper state。时间是官方 `get_obs` 所在 physics 边界的仿真时间；不冒充逐相机曝光时间。验收产物按实际 GPU trace 报告像素、state 与时钟核验范围。

成功、partial score、布局真值和 simulator privileged state 不进入 `Observation.extra`。native reward/done/score 与动作和物理步数进入 `StepResult.info.robodojo`。scorer 仅从完成的 `TrialRecord` 读取终态；外部 cutoff、基础设施错误和损坏布局不作为 policy failure 得分。

## 布局、结果与版本

benchmark seed `0/1/2` 选择 saved-layout 目录，layout ID 是原生 SeedManager 对匹配文件排序后的索引。它可能与文件后缀不同。Scene 保留 task、benchmark seed、layout 文件及 hash、上游/资产版本。Inspect 使用 eval seed、Scene init_seed 和 epoch 派生 policy trial seed；worker 单独记录它，不用 hashed seed 选择布局。

原生 `UnStableError` 和 `PhysXBrokenError` 会记录为布局排除，选择未尝试的替代布局并重启 worker；原生 resume counters 保留已完成结果。排除回合的真实 Inspect error record 独立保存，不计入 policy 分母。其他错误中止运行。requested、replacement、excluded、completed 四组 ID 必须完整对账。

原生结果 `success_rate` 为 `0..1`、聚合 `score` 为 `0..100`、detail `score` 为 `0..1`；`eval_time` 是完成回合数。Lia normalized score 为 `0..1`，保留 partial score。strict verifier 核对 manifest、原生 JSON、TrialRecord、布局、三路视频、Inspect frame sidecars、结束状态、动作序号和退出码。TrialRecord 的媒体路径相对于 run 保存，可以迁移目录后重读。

full-suite plan 从 pin 的 config inventory 与 summarizer 协议生成：54 configs × 3 seeds，共 6300 回合，base/random 配成 126 个 50 回合 cells。每个 job 指向确定 run ID、模型版本、源码、适配器版本与 runtime；汇总不扫描 latest。缺项、重复、混合版本或损坏媒体均拒绝。small hold smoke 与 synthetic fixtures 使用不同 scope，不提供 full-suite 性能结论。

## Simulator 版本

`official51` 使用官方 Isaac 5.1 / Python 3.11 stack。`isaac61` 使用本仓库 `pixi.lock` 的 Isaac 6.1 SDK 与独立 Python 3.12 overlay，保留确切 RoboDojo / IsaacLab / cuRobo fork pins，并应用可重放的 API 兼容 patch。profile、patch hash、完整源码清单与 runtime 版本必须匹配；升级 SDK 后须重跑 GPU 验收。SDK 版本不同的结果分别报告，不能声称与官方 5.1 的数值等价。

SDK 6 的 particle cloth API 已移除，两个 `fold_clothes` 配置在创建 worker 前明确拒绝。保留实现面向单个支持配置的 hold smoke；全套 plan 遇到任何未支持配置都会拒绝，不能把少于 54 个配置的结果标为官方 6300 回合报告。inventory 中的 runtime support 是静态兼容性声明，真实 reset/action/terminal 验收另列执行证据。

不同 profile 共用资产时，官方机器人路径模板使用真实资产安装目录生成，避免某个源码 export 的路径覆盖另一 runtime。迁移资产后须重新生成并核验。

## 当前集成边界

RoboDojo 的 `protocol.py`、`embodiment.py`、`runner.py`、`assets.py`、`artifacts.py` 等仍导入 `lia_workbench.record` 或 `lia_workbench.transport` 的旧接口；当前通用 record 不提供这些接口，transport 尚未恢复。`pyproject.toml` 中的依赖与 CLI 声明不构成可安装、可运行证明，synthetic 路径也受影响。

历史 artifact 只适用于生成它的源码和 runtime；恢复集成后重新核对版本、布局、媒体、动作计数、worker 退出与评分。
