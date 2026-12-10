from pathlib import Path

from linker_hand_o30i_ros2_sdk.core.canfd.linker_hand_o30i_control import (
    JOINT_NAMES,
    NAMES_EN,
)


def test_ros_joint_names_match_atomic_controller_channel_order():
    assert NAMES_EN == JOINT_NAMES
    assert len(JOINT_NAMES) == 20


def test_first_position_command_latches_then_rewrites_full_target_after_enable():
    source = (
        Path(__file__).resolve().parents[1]
        / "linker_hand_o30i_ros2_sdk"
        / "linker_hand_o30i.py"
    ).read_text(encoding="utf-8")
    run_loop = source.split("def run(self):", 1)[1]
    full_named_write = run_loop.index("self.linker_hand.set_target_position(full_pose)")
    full_named_enable = run_loop.index(
        "self.enable_motion_after_full_target(full_pose)", full_named_write
    )
    enable_helper = source.split("def enable_motion_after_full_target", 1)[1].split(
        "def run(self):", 1
    )[0]
    setup = enable_helper.index("self.linker_hand.setup()")
    rewrite = enable_helper.index("self.linker_hand.set_target_position(list(full_target))")
    ready = enable_helper.index("self.motion_ready = True")
    assert full_named_write < full_named_enable
    assert setup < rewrite < ready
    assert "O30I_MOTION_READY_FULL_TARGET_REWRITTEN_AFTER_ENABLE" in enable_helper


def test_complete_named_target_is_written_atomically_not_joint_by_joint():
    source = (
        Path(__file__).resolve().parents[1]
        / "linker_hand_o30i_ros2_sdk"
        / "linker_hand_o30i.py"
    ).read_text(encoding="utf-8")
    run_loop = source.split("def run(self):", 1)[1]
    full_branch = run_loop.split("elif is_full_target:", 1)[1].split(
        "elif self.linker_hand.set_joints(sparse_pose):", 1
    )[0]
    assert "self.linker_hand.set_target_position(full_pose)" in full_branch
    assert "self.enable_motion_after_full_target(full_pose)" in full_branch
    assert "self.linker_hand.set_joints" not in full_branch


def test_partial_first_target_cannot_enable_all_joints():
    source = (
        Path(__file__).resolve().parents[1]
        / "linker_hand_o30i_ros2_sdk"
        / "linker_hand_o30i.py"
    ).read_text(encoding="utf-8")
    assert "if not self.motion_ready and not is_full_target" in source
    assert "首次位置命令必须包含全部关节" in source
