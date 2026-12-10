# Driver sources

`linkerhand-ros2-sdk` is an unmodified Git submodule from
https://github.com/linker-bot/linkerhand-ros2-sdk, pinned to
`2052625c4ec1278052b2fdfa6da5a64f729f4561` (Apache-2.0).
We build its `linker_hand_ros2_sdk` ROS package and run the official
`linker_hand_sdk` executable with `hand_type=right`, `hand_joint=G20`.

The existing Sharpa ROS package is copied into
[`ros2/src/vendor/sharpa_driver`](../ros2/src/vendor/sharpa_driver), including
upstream tests and [source provenance](../ros2/src/vendor/sharpa_driver/UPSTREAM.md).
It requires the private `litchi-hardware[sharpa]` platform wheel.

The root Pixi manifest pins that wheel. After installing the default environment:

```bash
git submodule update --init -- third_party/linkerhand-ros2-sdk
pixi run --locked hand-drivers-build
pixi run --locked hand-drivers-check
```

The current `hand-drivers-check` selects Sharpa, Wuji and bringup tests.
It does not validate physical CAN traffic, hardware faults or the complete
LinkerHand driver path; the exact selection is defined in the root manifest.
See the [robot deployment entry](../docs/quickstart/README.md#robots) for current
Embodiment setup and the [robot package](../lia-robots/README.md#设备协议) for
protocol and source-timestamp limits. Driver fake modes do not prove physical
stop behavior.
