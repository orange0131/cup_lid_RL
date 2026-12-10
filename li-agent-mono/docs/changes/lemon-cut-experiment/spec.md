# Lemon-cut Workbench 实验

在 `lia_workbench.experiments.lemon_cut` 提供标准 `experiment(config)` 上下文，使用进程内 `franka_lsharpa_rg20` 本体和现有 Inspect `episode`。默认 MoveIt，可显式选择 PyRoki；不启动驱动、感知服务、MoveIt 或 Isaac。`robot_config` 为必填文件路径；本体控制频率默认 30 Hz，覆盖原始 CSV 的约 33.33 ms 采样。

实验负责装配、记录和资源生命周期，不复制 Policy 的阶段、几何、轨迹插值或动作循环。复用现有设备 codec 解析 Sharpa/G20 手部预设；ROS 增益参数通信及 Isaac 参数名转换放在 lia-robots 设备适配中。任务增益值和 CSV 不变。Isaac 使用 `/lia_sim` 的 `joint_gains.<joint>.stiffness/damping`；JTC 使用显式控制器节点的 `gains.<joint>.p/d`。拒绝不存在的参数，写入使用原子参数服务并读回；恢复失败必须使实验失败。

感知等待期间使用与本体一致的 ROS clock 检查捕获年龄，不要求额外读取本体或伪造新观测。本体观测携带 clock_id，感知 node 遵循 use_sim_time。取消信号直接查询 Workbench 当前执行上下文；推理／感知返回后不得继续下发动作。

Setup 创建资源、检查能力并 reset，Run 才开始感知与动作。Isaac 可通过现有 SceneControl/SceneEpisodes reset；真机不调用仿真服务。所有退出路径使用 episode 的 stop → policy.close → body.close 顺序，再关闭感知和独立 ROS 资源。部分准备失败也释放已创建资源。

Policy 在 complete 动作中请求 Inspect 停止，Workbench 不按阶段名字决定任务结束。记录本体模型及 digest、解析后的本体／任务配置、规划后端、阶段事件、感知变换、增益写入／恢复结果和最终 Policy result。sequence_complete 与 physical_success=None 分开；步数上限、取消、失败不记为成功。

使用测试内假本体和服务验证装配、两种后端选择、准备失败、取消、完成、stop/恢复顺序和记录；不导入 lia-robots 来构造实验测试本体。设备映射和增益适配在本体包用合成数据／隔离 ROS 参数服务测试。只完成软件验收，不启动现场设备。

实施顺序见[计划](plan.md)。
