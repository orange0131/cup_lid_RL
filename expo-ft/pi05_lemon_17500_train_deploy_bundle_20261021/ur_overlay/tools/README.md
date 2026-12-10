# UR 现场辅助工具

所有 UR 机械臂运动/电源工具默认只检查，必须明确添加 `--execute` 才会改变
机器人状态。使用前先启动 `start_dual_ur_driver.sh`，并把两台示教器置于
Remote Control。当前 Headless 配置不需要运行 External Control 程序。

```bash
source ./setup_env.sh
python tools/get_arm_joints.py
python tools/record_arm_joints.py --output records/ur_joints.csv --hz 20
python tools/move_arm_joints.py
python tools/move_arm_joints.py --execute
```

`tools/control_hand_sequence.py` 的灵巧手控制方式没有变化。完整流程见项目根目录
`README.md`。
