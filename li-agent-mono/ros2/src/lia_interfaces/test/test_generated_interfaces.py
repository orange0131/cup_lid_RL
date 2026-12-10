from __future__ import annotations

import importlib
import unittest
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from rosidl_runtime_py.utilities import get_action

EXPECTED_ACTIONS = {
    "CheckCutCompletion",
    "EstimateObjectPose",
    "HandCommand",
    "SegmentByText",
    "SegmentInstancesByText",
    "SkillExecution",
}


class GeneratedInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.share = Path(get_package_share_directory("lia_interfaces"))

    def test_installed_idl_matches_selected_contract_and_sources(self) -> None:
        action_directory = self.share / "action"
        installed = {path.stem: path for path in action_directory.glob("*.action")}
        self.assertEqual(EXPECTED_ACTIONS, set(installed))
        self.assertEqual(
            {path.stem for path in (self.share / "msg").glob("*.msg")},
            {"TeachingState", "ArmCommand", "ArmGoal", "ArmControlState"},
        )
        self.assertEqual(
            {path.stem for path in (self.share / "srv").glob("*.srv")},
            {"SetTeachingMode", "SetArmHold"},
        )
        source_directory = Path(__file__).resolve().parents[1] / "action"
        for name in EXPECTED_ACTIONS:
            with self.subTest(action=name):
                self.assertEqual(
                    (source_directory / f"{name}.action").read_text(),
                    installed[name].read_text(),
                )

    def test_every_selected_action_is_generated_and_importable(self) -> None:
        action_module = importlib.import_module("lia_interfaces.action")
        for removed in ("MotionPlan", "ExecuteMotion"):
            self.assertFalse(
                hasattr(action_module, removed),
                "Clean the old generated install before rebuilding",
            )
        for name in EXPECTED_ACTIONS:
            with self.subTest(action=name):
                action_type = getattr(action_module, name)
                self.assertIs(action_type, get_action(f"lia_interfaces/action/{name}"))
                for part in ("Goal", "Result", "Feedback"):
                    generated = getattr(action_type, part)
                    instance = generated()
                    self.assertTrue(callable(instance.get_fields_and_field_types))
                    self.assertIsInstance(instance.get_fields_and_field_types(), dict)

    def test_teaching_handshake_has_explicit_request_and_realtime_acknowledgement(self):
        from lia_interfaces.msg import TeachingState
        from lia_interfaces.srv import SetTeachingMode

        request = SetTeachingMode.Request(request_id=42, hold=True)
        state = TeachingState(
            request_id=request.request_id,
            holding=True,
            valid=True,
            joint_names=["joint1"],
            q=[0.2],
            dq=[0.0],
            hold_q=[0.2],
        )
        self.assertEqual(state.request_id, 42)
        self.assertTrue(state.valid and state.holding)

    def test_joint_goal_is_separate_from_legacy_position_stream(self):
        from lia_interfaces.msg import ArmCommand, ArmGoal

        command = ArmCommand(control_id=42, sequence=1, positions=[0.2] * 7)
        goal = ArmGoal(target=command, velocity_limit=0.72)
        self.assertEqual(goal.target.control_id, 42)
        self.assertEqual(goal.velocity_limit, 0.72)
        self.assertNotIn("velocity_limit", command.get_fields_and_field_types())


if __name__ == "__main__":
    unittest.main()
