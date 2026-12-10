# UR5e + Linker Hand 上层控制

配置入口是 `config/ur_right_hand.yaml`，联合程序是项目根目录的
`run_ur_right_hand.py`。双 Driver 下 UR 适配层分别读取 `/left/joint_states`、
`/right/joint_states`，并向各自命名空间中的
`scaled_joint_trajectory_controller/follow_joint_trajectory` 发送轨迹 action；
灵巧手客户端及 ROS 2 话题保持不变。

完整的环境、示教、记录和复现流程见项目根目录 `README.md`。
