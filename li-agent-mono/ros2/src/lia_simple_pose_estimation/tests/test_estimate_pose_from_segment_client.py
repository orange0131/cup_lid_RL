from lia_simple_pose_estimation.estimate_pose_from_segment_client import _parse_args


def test_client_argparse_ignores_ros_arguments():
    parsed = _parse_args(
        [
            "lemon",
            "--target-frame",
            "lia_root",
            "--ros-args",
            "-r",
            "__node:=debug_pose",
        ]
    )

    assert parsed.prompt == "lemon"
    assert parsed.target_frame == "lia_root"
