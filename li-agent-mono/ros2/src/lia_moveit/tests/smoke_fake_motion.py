"""Run after sourcing the workspace: python3 tests/smoke_fake_motion.py.

Starts its own fake stack in the caller's ROS domain and verifies planning and
trajectory execution. Does not connect to a robot. Not part of colcon unit tests.
"""

import os
from collections import deque
import signal
import subprocess
import tempfile
import time

os.environ["ROS_LOCALHOST_ONLY"] = "1"

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from controller_manager_msgs.srv import ListHardwareComponents
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan
from sensor_msgs.msg import JointState


def main():
    log_path = tempfile.mktemp(prefix="lia-fake-motion-", suffix=".log")
    with open(log_path, "w") as log:
        process = subprocess.Popen(
            [
                "ros2",
                "launch",
                "lia_moveit",
                "moveit.launch.py",
                "use_fake_hardware:=true",
                "use_rviz:=false",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        rclpy.init()
        node = Node("lia_fake_motion_check")
        latest = deque(maxlen=1)
        node.create_subscription(
            JointState, "/joint_states", lambda msg: latest.append(msg), 1
        )

        def wait(future, timeout=15):
            rclpy.spin_until_future_complete(node, future, timeout_sec=timeout)
            assert future.done(), f"ROS request timed out; see {log_path}"
            return future.result()

        try:
            hardware = node.create_client(
                ListHardwareComponents, "/controller_manager/list_hardware_components"
            )
            assert hardware.wait_for_service(timeout_sec=15), log_path
            components = wait(
                hardware.call_async(ListHardwareComponents.Request())
            ).component
            assert len(components) == 2
            assert all(
                item.class_type == "mock_components/GenericSystem"
                for item in components
            )
            planner = node.create_client(GetMotionPlan, "/plan_kinematic_path")
            assert planner.wait_for_service(timeout_sec=15), log_path
            execution = ActionClient(node, ExecuteTrajectory, "/execute_trajectory")
            assert execution.wait_for_server(timeout_sec=15), log_path
            deadline = time.monotonic() + 10
            while not latest and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.1)
            assert latest, "No joint state received"
            # Let controller spawners finish before requesting execution.
            for side in ("left", "right"):
                from control_msgs.action import FollowJointTrajectory

                client = ActionClient(
                    node,
                    FollowJointTrajectory,
                    f"/{side}_arm_controller/follow_joint_trajectory",
                )
                assert client.wait_for_server(timeout_sec=15)
                client.destroy()
            for pipeline, planner_id in (
                ("ompl", "RRTConnectkConfigDefault"),
                ("pilz_industrial_motion_planner", "PTP"),
            ):
                rclpy.spin_once(node, timeout_sec=0.1)
                request = GetMotionPlan.Request()
                req = request.motion_plan_request
                req.group_name = "left_arm"
                req.pipeline_id = pipeline
                req.planner_id = planner_id
                req.allowed_planning_time = 5.0
                req.max_velocity_scaling_factor = 0.1
                req.max_acceleration_scaling_factor = 0.1
                req.start_state.joint_state = latest[-1]
                target = Constraints()
                for name, position in zip(latest[-1].name, latest[-1].position):
                    if name.startswith("left_fr3v2_joint"):
                        target.joint_constraints.append(
                            JointConstraint(
                                joint_name=name,
                                position=position
                                + (0.01 if name.endswith("joint1") else 0.0),
                                tolerance_above=0.001,
                                tolerance_below=0.001,
                                weight=1.0,
                            )
                        )
                req.goal_constraints = [target]
                response = wait(planner.call_async(request)).motion_plan_response
                assert response.error_code.val == MoveItErrorCodes.SUCCESS, (
                    pipeline,
                    response.error_code,
                    log_path,
                )
                goal = wait(
                    execution.send_goal_async(
                        ExecuteTrajectory.Goal(trajectory=response.trajectory)
                    )
                )
                assert goal.accepted
                result = wait(goal.get_result_async())
                assert result.result.error_code.val == MoveItErrorCodes.SUCCESS, (
                    pipeline,
                    result,
                    log_path,
                )
                print(f"{pipeline}: planned and executed successfully")
        finally:
            node.destroy_node()
            rclpy.shutdown()
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            print(f"Launch log: {log_path}")


if __name__ == "__main__":
    main()
