import multiprocessing

import numpy as np

from franka_wuji_rl.client import ClientConfig, RobotClient
from franka_wuji_rl.rewards import HumanReward
from franka_wuji_rl.types import MODEL_JOINTS


def serve_robot(connection, shutdown):
    from inspect_robots.embodiment import EmbodimentInfo
    from inspect_robots.spaces import ActionSemantics, Box, CameraSpec, ObservationSpace, StateField, StateSpec
    from inspect_robots.types import Observation, StepResult
    from lia_robots.core.clock import MonotonicClock
    from lia_robots.core.embodiment import Chain, Model
    from lia_robots.daemon import EmbodimentServer

    names = MODEL_JOINTS[:7] + MODEL_JOINTS[27:34] + MODEL_JOINTS[7:27] + MODEL_JOINTS[34:]

    class Body:
        native_streams = {}
        command_inputs = {}

        def __init__(self):
            self.clock = MonotonicClock()
            self.q = np.arange(54, dtype=np.float32) / 100
            self.info = EmbodimentInfo(
                name="franka_wire_test", control_hz=30., is_simulated=True,
                action_space=Box((54,), np.full(54, -3.), np.full(54, 3.),
                                 ActionSemantics("joint_pos", dim_labels=names, max_step=(.1,) * 54)),
                observation_space=ObservationSpace(
                    cameras=tuple(CameraSpec(k, 4, 5) for k in ("cam0", "cam1", "cam2")),
                    state=StateSpec((StateField("joint_pos", (54,), "rad"),))),
            )
            links = ''.join(f'<link name="l{i}"/>' for i in range(55))
            joints = ''.join(f'<joint name="{name}" type="revolute"><parent link="l{i}"/>'
                             f'<child link="l{i+1}"/><axis xyz="0 0 1"/>'
                             '<limit lower="-3" upper="3" effort="1" velocity="1"/></joint>'
                             for i, name in enumerate(names))
            self.model = Model(f'<robot name="wire_test">{links}{joints}</robot>',
                               (Chain("all", "l0", "l54", names, names),))

        def observe(self):
            stamp = self.clock.now_ns() / 1e9
            return Observation(state={"joint_pos": self.q.copy()}, state_time=stamp,
                               images={f"cam{i}": np.full((4, 5, 3), 10 + i, np.uint8) for i in range(3)},
                               image_times={f"cam{i}": stamp for i in range(3)}, extra={"clock_id": self.clock.id})

        def reset(self, scene, *, seed=None):
            return self.observe()

        def step(self, action):
            self.q = (self.q + np.asarray(action.data, dtype=np.float32)) / 2
            return StepResult(self.observe())

        def stop(self):
            pass

        def close(self):
            pass

    with EmbodimentServer(Body(), robot_id="franka", endpoint="ws://127.0.0.1:0", heartbeat_s=.1) as server:
        connection.send(server.endpoint)
        shutdown.wait(20)


def test_remote_client_54d_three_cameras_across_processes():
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    shutdown = context.Event()
    process = context.Process(target=serve_robot, args=(sender, shutdown))
    process.start()
    sender.close()
    try:
        assert receiver.poll(10), "robotd mock did not start"
        endpoint = receiver.recv()
        config = ClientConfig("pick tomato", 30.)
        for index in range(2):
            client = RobotClient.connect(endpoint, "franka", config, HumanReward(lambda: "1"), heartbeat_s=.1)
            try:
                before = client.start(f"wire-{index}")
                result = client.step(before.joints + .05)
                np.testing.assert_allclose(result.context.action, before.joints + .05, atol=1e-7)
                np.testing.assert_allclose(result.context.after.joints, before.joints + .025, atol=1e-7)
                for camera, value in zip(("base", "left_wrist", "right_wrist"), (10, 11, 12), strict=True):
                    np.testing.assert_array_equal(result.context.after.images[camera], np.full((4, 5, 3), value, np.uint8))
                    assert result.context.after.image_times[camera] == result.context.after.state_time
                assert result.verdict.success and result.context.after.clock_id == before.clock_id
                client.stop()
            finally:
                client.close()
    finally:
        shutdown.set()
        process.join(10)
        if process.is_alive():
            process.terminate()
            process.join(5)
        receiver.close()
    assert process.exitcode == 0
