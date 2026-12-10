# lia_scene_calibration

本包保留安装 TF／旧相机标定的 ROS 兼容入口，以及独立的桌面 CollisionObject 发布器。当前标定入口不可运行：Python shim 仍导入已删除的 `lia_robots.calibration.legacy`、`lia_robots.transport.legacy_calibration_ros` 和 `lia_robots.transport.calibration_ros`。

## 当前安装标定

当前本体使用 `lia_robots.core.calibration` 的 `load_mounts()`／`mount()`，直接将安装测量写入 `Model.urdf`。格式与模型 digest 见 [lia-robots](../../../lia-robots/README.md#模型与标定)。该模块不提供旧 TF publisher，也不自动支持历史 `extrinsics.json`。

`installation-tf-publisher`、`scene-tf-publisher`、对应 launch 和 `lia-robots-calibration-tf` 的元数据仍在，但不能把安装成功当作可启动。组合它们的 `lia_bringup/perception.launch.py` 和完整 lemon-cut 服务同样需要迁移。

## 桌面场景发布

`tabletop_scene_publisher.py` 本身只依赖 ROS、TF 与 MoveIt 消息。它读取显式参数 `base_frame`、`tabletop_frame`、`tabletop_size_xyz`、`tabletop_center_xyz`，可选 `tabletop_object_id` 和 `collision_object_topic`；等待 TF 与订阅者就绪后发布一次持久 CollisionObject。

这份桌面几何是外部规划场景，不是机器人安装标定，也不能直接用于当前要求空环境的 `lia_robots.planning.moveit.MoveIt`。独立发布器的存在不表示组合 launch 中失效的标定节点已恢复。

## 配置与验证

参数模板在 `config/calibration.yaml`，合成测试数据在 `tests/fixtures/`；没有生产测量 fallback。恢复标定 TF 时需协调 child frame 的唯一发布者、来源时间、测量适用的本体身份及模型，不能直接复用旧数据格式。

现存标定测试引用旧模块，`ros-check` 中相应范围不能作为当前可通过的检查。
