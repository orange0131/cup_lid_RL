#!/usr/bin/env python3
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deploy_lemon_dp3 import LemonDeployment


class LeftOnlyTest(unittest.TestCase):
    def deployment(self):
        value = object.__new__(LemonDeployment)
        value.settings = {
            "left_hand_hold": list(range(20)), "dashboard_check_period_s": 2,
            "trajectory_duration_s": 0.15,
        }
        value.left_only = True
        value.run_pickup = False
        value.controlled_sides = ("left",)
        value.last_dashboard_check = 0
        value.hands = SimpleNamespace(clients={"left": SimpleNamespace(move_position=Mock())})
        value.library = SimpleNamespace()
        value.arms = {
            "left": SimpleNamespace(
                stream_state=Mock(return_value={"program_running": True, "speed_scaling": 1,
                                                "limits": True, "joint_positions": [0] * 6}),
                config=SimpleNamespace(joint_limit_deg=360),
                check_motion_ready=Mock(), hold_current_position=Mock(return_value=[0] * 6),
            ),
            "right": SimpleNamespace(
                stream_state=Mock(return_value={"program_running": False, "speed_scaling": 0,
                                                "limits": True, "joint_positions": [0] * 6}),
                config=SimpleNamespace(joint_limit_deg=360),
                check_motion_ready=Mock(side_effect=AssertionError("right readiness checked")),
                hold_current_position=Mock(side_effect=AssertionError("right hold sent")),
            ),
        }
        return value

    def test_prepare_runtime_and_close_hold_never_command_right(self):
        value = self.deployment()
        value.prepare()
        value.hands.clients["left"].move_position.assert_called_once()
        value.arms["left"].stream_state.assert_not_called()
        value.arms["right"].stream_state.assert_not_called()
        snapshots = value.runtime_ready()
        self.assertFalse(snapshots["right"]["program_running"])
        value.hold()
        value.arms["left"].hold_current_position.assert_called_once()
        self.assertEqual(value.arms["right"].hold_current_position.call_count, 0)
        self.assertEqual(value.arms["right"].check_motion_ready.call_count, 0)


if __name__ == "__main__":
    unittest.main()
